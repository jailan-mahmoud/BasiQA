import datetime,random,copy
import logging
import math
import time
from matplotlib.pyplot import axis
import torch
from os import path as osp
import pandas as pd
import numpy as np
from tqdm import tqdm

from data import build_dataloader, build_dataset
from data.data_sampler import EnlargedSampler
from data.prefetch_dataloader import CPUPrefetcher, CUDAPrefetcher
from models import build_model
# import archs
from utils import (AvgTimer, MessageLogger, check_resume, get_env_info, get_root_logger, get_time_str,
                           init_tb_logger, init_wandb_logger, make_exp_dirs, mkdir_and_rename, scandir)
from utils.options import copy_opt_file, dict2str, parse_options


def init_tb_loggers(opt):
    # initialize wandb logger before tensorboard logger to allow proper sync
    if (opt['logger'].get('wandb') is not None) and (opt['logger']['wandb'].get('project')
                                                     is not None) and ('debug' not in opt['name']):
        assert opt['logger'].get('use_tb_logger') is True, ('should turn on tensorboard when using wandb')
        init_wandb_logger(opt)
    tb_logger = None
    if opt['logger'].get('use_tb_logger') and 'debug' not in opt['name']:
        tb_logger = init_tb_logger(log_dir=osp.join(opt['root_path'], 'tb_logger', opt['name']))
    return tb_logger


def create_train_val_dataloader(opt, logger):
    # create train and val dataloaders
    train_loader, val_loaders = None, []
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            dataset_enlarge_ratio = dataset_opt.get('dataset_enlarge_ratio', 1)
            train_set = build_dataset(dataset_opt)
            train_sampler = EnlargedSampler(train_set, opt['world_size'], opt['rank'], dataset_enlarge_ratio)
            train_loader = build_dataloader(
                train_set,
                dataset_opt,
                num_gpu=opt['num_gpu'],
                dist=opt['dist'],
                sampler=train_sampler,
                seed=opt['manual_seed'])

            num_iter_per_epoch = math.ceil(
                len(train_set) * dataset_enlarge_ratio / (dataset_opt['batch_size_per_gpu'] * opt['world_size']))
            total_iters = int(opt['train']['total_iter'])
            total_epochs = math.ceil(total_iters / (num_iter_per_epoch))
            logger.info('Training statistics:'
                        f'\n\tNumber of train images: {len(train_set)}'
                        f'\n\tDataset enlarge ratio: {dataset_enlarge_ratio}'
                        f'\n\tBatch size per gpu: {dataset_opt["batch_size_per_gpu"]}'
                        f'\n\tWorld size (gpu number): {opt["world_size"]}'
                        f'\n\tRequire iter number per epoch: {num_iter_per_epoch}'
                        f'\n\tTotal epochs: {total_epochs}; iters: {total_iters}.')
        elif phase.split('_')[0] == 'val':
            val_set = build_dataset(dataset_opt)
            val_loader = build_dataloader(
                val_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
            logger.info(f'Number of val images/folders in {dataset_opt["name"]}: {len(val_set)}')
            val_loaders.append(val_loader)
        else:
            raise ValueError(f'Dataset phase {phase} is not recognized.')

    return train_loader, train_sampler, val_loaders, total_epochs, total_iters

def get_round_ids(opt):
    """Rounds this run trains: `round_ids` if given (e.g. [3]), else 0 .. round-1."""
    if opt.get('round_ids') is not None:
        ids = opt['round_ids']
        return [int(ids)] if isinstance(ids, int) else [int(i) for i in ids]
    return list(range(opt['round'] if opt['multitrain'] else 1))


def copy_fixed_split(round_num, opt, logger):
    """Copy the pre-drawn split of this round (tools/make_splits.py) into the models folder.

    Files keep the names the rest of the code expects: <r>_train.csv (training),
    <r>_test.csv (validation, as in the authors' code) and <r>_holdout.csv (test).
    """
    split_dir = opt['split_dir']
    csv_save_path = osp.join('experiments', opt['name'], 'models')
    parts = {'train': 'train', 'val': 'test', 'test': 'holdout'}
    sizes = {}
    for src, dst in parts.items():
        frame = pd.read_csv(osp.join(split_dir, f'{round_num}_{src}.csv'))
        frame.to_csv(osp.join(csv_save_path, f'{round_num}_{dst}.csv'))
        sizes[src] = len(frame)
    logger.info(f'Round {round_num} fixed split from {split_dir}: train {sizes["train"]}, '
                f'val {sizes["val"]}, held-out test {sizes["test"]}')


def prune_checkpoints(opt, round_num, keep_iter):
    """Delete this round's older numbered checkpoints, keeping only `keep_iter` (and `latest`)."""
    import glob, os
    models = opt['path']['models']
    for path in glob.glob(osp.join(models, f'{round_num}_net_g_*.pth')):
        tag = osp.basename(path)[len(f'{round_num}_net_g_'):-len('.pth')]
        if tag.isdigit() and int(tag) != keep_iter:
            os.remove(path)
    for path in glob.glob(osp.join(opt['path']['training_states'], '*.state')):
        tag = osp.basename(path)[:-len('.state')]
        if tag.isdigit() and int(tag) != keep_iter:
            os.remove(path)


def append_val_history(opt, round_num, current_iter, metric_results):
    """Append one validation result to experiments/<name>/val_history.csv (survives resuming)."""
    path = osp.join(opt['path']['experiments_root'], 'val_history.csv')
    row = pd.DataFrame([{'round': round_num, 'iter': current_iter, **metric_results}])
    row.to_csv(path, mode='a', header=not osp.exists(path), index=False)


def save_best_checkpoint(opt, model, round_num, current_iter, metric_results, logger):
    """Keep <round>_net_g_best.pth: the weights with the highest validation PRsum (SRCC + PLCC) so far.

    Separate from the regular checkpoints, so pruning and resuming are unaffected. The earlier values
    come from val_history.csv, so the comparison survives a resume; ties keep the earlier weights.
    """
    import json
    path = osp.join(opt['path']['experiments_root'], 'val_history.csv')
    hist = pd.read_csv(path)
    earlier = hist[(hist['round'] == round_num) & (hist['iter'] < current_iter)]['PRsum']
    score = float(metric_results['PRsum'])
    if len(earlier) and score <= earlier.max():
        return
    if hasattr(model, 'net_g_ema'):
        model.save_network([model.net_g, model.net_g_ema], 'net_g', 'best', round=round_num,
                           param_key=['params', 'params_ema'])
    else:
        model.save_network(model.net_g, 'net_g', 'best', round=round_num)
    info = {'iter': current_iter, **{k: float(v) for k, v in metric_results.items()}}
    with open(osp.join(opt['path']['models'], f'{round_num}_net_g_best.json'), 'w') as f:
        json.dump(info, f, indent=2)
    logger.info(f'New best validation PRsum {score:.4f} at iter {current_iter}: saved {round_num}_net_g_best.pth')


def fetch_train_val_dataloader(round_num, opt, logger):
    # random fetch a new train and val dataloaders
    #csv will be saved in models folder
    train_loader, val_loaders = None, []
    if opt.get('split_dir'):
        copy_fixed_split(round_num, opt, logger)
        return build_round_loaders(round_num, opt, logger)
    fetch_path = opt['random_fetch_path']
    if fetch_path.lower().endswith(('.xlsx', '.xls')):
        raw_data = pd.read_excel(fetch_path)
    else:
        raw_data = pd.read_csv(fetch_path)
    # load data
    pd_data = pd.DataFrame(raw_data)
    image_names = pd_data['file_name'].tolist()
    # FIQS files use 'meanOpinionScore'; older score lists use 'opinion_score'
    score_col = 'meanOpinionScore' if 'meanOpinionScore' in pd_data.columns else 'opinion_score'
    scores = pd_data[score_col].tolist()
    total_len=len(scores)
    val_num=int(opt['val_ratio']*total_len)
    # optional held-out test split (never seen in training or validation),
    # saved as {round}_holdout.csv for evaluation with test.py afterwards
    holdout_num=int(opt.get('test_ratio',0)*total_len)
    holdout_names=[]
    holdout_scores=[]
    for i in range(0,holdout_num):
        fortune=random.randrange(0,len(scores))
        holdout_names.append(image_names.pop(fortune))
        holdout_scores.append(scores.pop(fortune))
    test_names=[]
    test_scores=[]
    for i in range(0,val_num):
        fortune=random.randrange(0,len(scores))
        test_names.append(image_names.pop(fortune))
        test_scores.append(scores.pop(fortune))

    # write both column names so every score dataset class can read the split files
    train_pd=pd.DataFrame({'file_name': image_names,
                             'meanOpinionScore': scores,
                             'opinion_score': scores,})
    test_pd=pd.DataFrame({'file_name': test_names,
                          'meanOpinionScore': test_scores,
                          'opinion_score': test_scores,})

    csv_save_path= osp.join('experiments', opt['name'], 'models')
    saving1=train_pd.to_csv(osp.join(csv_save_path,f'{round_num}_train.csv'))
    saving2=test_pd.to_csv(osp.join(csv_save_path,f'{round_num}_test.csv'))
    if holdout_num>0:
        holdout_pd=pd.DataFrame({'file_name': holdout_names,
                                 'meanOpinionScore': holdout_scores,
                                 'opinion_score': holdout_scores,})
        holdout_pd.to_csv(osp.join(csv_save_path,f'{round_num}_holdout.csv'))
        logger.info(f'Round {round_num} split: train {len(image_names)}, val {len(test_names)}, '
                    f'held-out test {len(holdout_names)}')
    return build_round_loaders(round_num, opt, logger)


def build_round_loaders(round_num, opt, logger):
    """Build the train and val dataloaders from this round's split files in the models folder."""
    train_loader, val_loaders = None, []
    csv_save_path = osp.join('experiments', opt['name'], 'models')
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            dataset_enlarge_ratio = dataset_opt.get('dataset_enlarge_ratio', 1)
            dataset_opt['csv_path']=osp.join(csv_save_path,f'{round_num}_train.csv')
            train_set = build_dataset(dataset_opt)
            train_sampler = EnlargedSampler(train_set, opt['world_size'], opt['rank'], dataset_enlarge_ratio)
            train_loader = build_dataloader(
                train_set,
                dataset_opt,
                num_gpu=opt['num_gpu'],
                dist=opt['dist'],
                sampler=train_sampler,
                seed=opt['manual_seed'])

            num_iter_per_epoch = math.ceil(
                len(train_set) * dataset_enlarge_ratio / (dataset_opt['batch_size_per_gpu'] * opt['world_size']))
            total_iters = int(opt['train']['total_iter'])
            total_epochs = math.ceil(total_iters / (num_iter_per_epoch))
            logger.info('Training statistics:'
                        f'\n\tNumber of train images: {len(train_set)}'
                        f'\n\tDataset enlarge ratio: {dataset_enlarge_ratio}'
                        f'\n\tBatch size per gpu: {dataset_opt["batch_size_per_gpu"]}'
                        f'\n\tWorld size (gpu number): {opt["world_size"]}'
                        f'\n\tRequire iter number per epoch: {num_iter_per_epoch}'
                        f'\n\tTotal epochs: {total_epochs}; iters: {total_iters}.')
        elif phase.split('_')[0] == 'val':
            dataset_opt['csv_path']=osp.join(csv_save_path,f'{round_num}_test.csv')
            val_set = build_dataset(dataset_opt)
            val_loader = build_dataloader(
                val_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
            logger.info(f'Number of val images/folders in {dataset_opt["name"]}: {len(val_set)}')
            val_loaders.append(val_loader)
        else:
            raise ValueError(f'Dataset phase {phase} is not recognized.')

    return train_loader, train_sampler, val_loaders, total_epochs, total_iters



def load_resume_state(opt):
    resume_state_path = None
    if opt['auto_resume']:
        state_path = osp.join('experiments', opt['name'], 'training_states')
        if osp.isdir(state_path):
            states = list(scandir(state_path, suffix='state', recursive=False, full_path=False))
            if len(states) != 0:
                states = [float(v.split('.state')[0]) for v in states]
                resume_state_path = osp.join(state_path, f'{max(states):.0f}.state')
                opt['path']['resume_state'] = resume_state_path
    else:
        if opt['path'].get('resume_state'):
            resume_state_path = opt['path']['resume_state']

    if resume_state_path is None:
        resume_state = None
    else:
        device_id = torch.cuda.current_device()
        resume_state = torch.load(resume_state_path, map_location=lambda storage, loc: storage.cuda(device_id))
        check_resume(opt, resume_state['iter'])
        # training states carry no round number, so resuming is only defined for a run of one round;
        # this code saves networks as <round>_net_g_<iter>.pth, not the net_g_<iter>.pth check_resume sets
        round_ids = get_round_ids(opt)
        if len(round_ids) != 1:
            raise ValueError('Resuming needs a run of exactly one round: set round_ids, e.g. round_ids=[3]')
        opt['path']['pretrain_network_g'] = osp.join(
            opt['path']['models'], f'{round_ids[0]}_net_g_{resume_state["iter"]}.pth')
    return resume_state


def train_pipeline(root_path):
    # parse options, set distributed setting, set ramdom seed
    opt, args = parse_options(root_path, is_train=True)
    opt['root_path'] = root_path


  # multi round train
    torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    # load resume states if necessary
    resume_state = load_resume_state(opt)
    # mkdir for experiments and logger
    if resume_state is None:
        make_exp_dirs(opt)
        if opt['logger'].get('use_tb_logger') and 'debug' not in opt['name'] and opt['rank'] == 0:
            mkdir_and_rename(osp.join(opt['root_path'], 'tb_logger', opt['name']))

    # copy the yml file to the experiment root
    copy_opt_file(args.opt, opt['path']['experiments_root'])

    # WARNING: should not use get_root_logger in the above codes, including the called functions
    # Otherwise the logger will not be properly initialized
    log_file = osp.join(opt['path']['log'], f"train_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(logger_name='basiqa', log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))
    # initialize wandb and tb loggers
    tb_logger = init_tb_loggers(opt)

    # set the multi round
    round_ids = get_round_ids(opt)
    train_round = len(round_ids)
    logger.info(f'Model will be trained for {train_round} times (rounds {round_ids})')

    store_best=[]

    for round_pos, multi_round in enumerate(round_ids):
      # seed each round on its own, so a round gives the same run whether it is trained alone or after others
      if opt.get('seed_per_round', False):
        from utils import set_random_seed
        set_random_seed(opt['manual_seed'] + multi_round)
        logger.info(f'Round {multi_round}: random seed {opt["manual_seed"] + multi_round}')
      # create train and validation dataloaders
      if opt['dataset_random_fetch']:
        result=fetch_train_val_dataloader(multi_round, opt, logger)
      else:
        result = create_train_val_dataloader(opt, logger)
      train_loader, train_sampler, val_loaders, total_epochs, total_iters = result

      # create model
      model = build_model(opt)
      if resume_state and round_pos == 0:  # resume training (only the round the state belongs to)
          model.resume_training(resume_state)  # handle optimizers and schedulers
          logger.info(f"Resuming training from epoch: {resume_state['epoch']}, " f"iter: {resume_state['iter']}.")
          start_epoch = resume_state['epoch']
          current_iter = resume_state['iter']
      else:
          start_epoch = 0
          current_iter = 0

      # create message logger (formatted outputs)
      msg_logger = MessageLogger(opt, current_iter, tb_logger)

      # dataloader prefetcher
      prefetch_mode = opt['datasets']['train'].get('prefetch_mode')
      if prefetch_mode is None or prefetch_mode == 'cpu':
          prefetcher = CPUPrefetcher(train_loader)
      elif prefetch_mode == 'cuda':
          prefetcher = CUDAPrefetcher(train_loader, opt)
          logger.info(f'Use {prefetch_mode} prefetch dataloader')
          if opt['datasets']['train'].get('pin_memory') is not True:
              raise ValueError('Please set pin_memory=True for CUDAPrefetcher.')
      else:
          raise ValueError(f'Wrong prefetch_mode {prefetch_mode}.' "Supported ones are: None, 'cuda', 'cpu'.")

      # training
      logger.info(f'Start training from epoch: {start_epoch}, iter: {current_iter}')
      data_timer, iter_timer = AvgTimer(), AvgTimer()
      start_time = time.time()

      # the saving model mode was changed into save current best only
      # this is very important for long term training
      # saving quite some storage!!!
      save_best_mode=True if opt['logger']['save_best'] else False
      # progress bar over iterations (rank 0 only); set train.pbar: false to disable
      use_pbar = opt['train'].get('pbar', True) and opt['rank'] == 0
      pbar = tqdm(total=total_iters, initial=current_iter, unit='iter', dynamic_ncols=True,
                  desc=f'Round {multi_round} ({round_pos + 1}/{train_round})', disable=not use_pbar)
      last_best={}

      # begin
      for epoch in range(start_epoch, total_epochs + 1):
          train_sampler.set_epoch(epoch)
          prefetcher.reset()
          train_data = prefetcher.next()

          while train_data is not None:
              data_timer.record()

              current_iter += 1
              if current_iter > total_iters:
                  break
              # update learning rate
              model.update_learning_rate(current_iter, warmup_iter=opt['train'].get('warmup_iter', -1))
              # training
              model.feed_data(train_data)
              model.optimize_parameters(current_iter)
              iter_timer.record()
              pbar.update(1)
              if current_iter == 1:
                  # reset start time in msg_logger for more accurate eta_time
                  # not work in resume mode
                  msg_logger.reset_start_time()
              # log
              if current_iter % opt['logger']['print_freq'] == 0:
                  log_vars = {'epoch': epoch, 'iter': current_iter}
                  log_vars.update({'lrs': model.get_current_learning_rate()})
                  log_vars.update({'time': iter_timer.get_avg_time(), 'data_time': data_timer.get_avg_time()})
                  log_vars.update(model.get_current_log())
                  msg_logger(log_vars)
                  pbar.set_postfix({k: f'{v:.4f}' for k, v in model.get_current_log().items()})

              # validation
              if opt.get('val') is not None and (current_iter % opt['val']['val_freq'] == 0):
                  if len(val_loaders) > 1:
                      logger.warning('Multiple validation datasets are *only* supported by SRModel.')
                  for val_loader in val_loaders:
                      model.validation(val_loader, current_iter, tb_logger, opt['val']['save_img'])
                  append_val_history(opt, multi_round, current_iter, model.metric_results)
                  if opt['logger'].get('save_best_checkpoint', False):
                      save_best_checkpoint(opt, model, multi_round, current_iter, model.metric_results, logger)

              # save models and training states
              # the saving model mode was changed into save current best only
              # this is very important for long term training
              # saving quite some storage!!!
              if current_iter % opt['logger']['save_checkpoint_freq'] == 0:
                if save_best_mode:
                  if last_best==model.best_metric_results:
                    logger.info('Nothing better. Not saving models and training states.')
                  else:
                    logger.info('Found better metrics! Saving models and training states.')
                    model.save(epoch, current_iter, multi_round)
                    last_best=copy.deepcopy(model.best_metric_results)

                else:
                  logger.info('Saving models and training states.')
                  model.save(epoch, current_iter, multi_round)
                  if opt['logger'].get('keep_last_checkpoint', False):
                    prune_checkpoints(opt, multi_round, current_iter)

              data_timer.start()
              iter_timer.start()
              train_data = prefetcher.next()
          # end of iter
      # end of epoch
      pbar.close()

      consumed_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
      logger.info(f'End of training. Time consumed: {consumed_time}')
      logger.info('Save the latest model.')
      model.save(epoch=-1, current_iter=-1,multi_round=multi_round)  # -1 stands for the latest
      if opt.get('val') is not None:
          for val_loader in val_loaders:
              model.validation(val_loader, current_iter, tb_logger, opt['val']['save_img'])
      store_best.append(model.best_metric_results)
    get_best_median(store_best,logger)
    if tb_logger:
        tb_logger.close()

def get_best_median(best_collect,logger):
  sub_best=best_collect[0]
  # build a list for all of the metric results
  for dataset, dataset_value in sub_best.items():
    # print(dataset)
    metrics=[]
    better=[]
    mat_value=[]
    iter_value=[]
    for metric,met_values in dataset_value.items():
      metrics.append(metric)
      better.append(sub_best[dataset][metric]["better"])
      mat_value.append([])
      iter_value.append([])
      # logger.info(f'{metric}'
      #                   f'\tBest: {best[dataset][metric]["val"]:.4f} @ '
      #                   f'{best[dataset][metric]["iter"]} iter')
  # collect the values
  for best in best_collect:
      for dataset, dataset_value in best.items():
        # print(dataset)
        for ind in range(0,len(metrics)):
          mat_value[ind].append(best[dataset][metrics[ind]]["val"])
          iter_value[ind].append(best[dataset][metrics[ind]]["iter"])

        for metric,met_values in dataset_value.items():
          logger.info(f'\tBest: {best[dataset][metric]["val"]:.4f} @ '
                            f'{best[dataset][metric]["iter"]} iter'
                            f'{metric}')
      # logger.info('\n')
  results=np.array(mat_value)
  medians=np.median(results,axis=1)
  log_str1='Train val results:\n'
  log_str2='Median results (even times trainning would use an average of median 2 results):\n'
  for ind in range(0,len(metrics)):
    if better[ind]=='higher':
      best_ind=np.argmax(results[ind])
    else:
      best_ind=np.argmin(results[ind])
    log_str1+='Best '+metrics[ind]+': {} @ iter {} in train {}\n'.format(mat_value[ind][best_ind],iter_value[ind][best_ind],best_ind)
    log_str2+='Median '+metrics[ind]+': {}\n'.format(medians[ind])

  logger.info(log_str1)
  logger.info(log_str2)

  return





if __name__ == '__main__':
    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    train_pipeline(root_path)
