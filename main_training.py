import argparse
import copy
import json
import os
import logging
from typing import Iterator
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
import math
from pathlib import Path
import json
from torchvision import transforms
from transformers import GPT2Tokenizer, GPT2Model
from transformers import BertTokenizer, BertModel
import os
from transformers import GPT2TokenizerFast
from transformers import GPT2Tokenizer, GPT2LMHeadModel, GPT2Config
from torchvision import transforms
from text_helper import TextHelper
logger = logging.getLogger("logger")
import yaml
try:
    from yaml import CLoader as Loader, CDumper as Dumper
except ImportError:
    from yaml import Loader, Dumper
import time
import numpy as np
import random
from utils.text_load import *
import wandb
from train_funcs import train
from test_funcs import test_reddit_lstm, test_sentiment, test_reddit_gpt2

# Import Simplified XAI modules for layer tracking
try:
    from xai import (
        SimpleLayerTracker, ClientUpdateTracker,
        register_lstm_hooks, unregister_lstm_hooks, WeightDeltaTracker,
        LogitsLensAnalyzer, 
        SaliencyMapAnalyzer,
        L2NormDriftAnalyzer,
        DeltaMagnitudeStabilityAnalyzer,
        LayerComparisonHeatmapAnalyzer
    )
    XAI_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Simplified XAI modules not available: {e}")
    XAI_AVAILABLE = False

torch.manual_seed(1)
torch.cuda.manual_seed(1)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled=False
random.seed(0)
np.random.seed(0)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def check_params(params):
    """
    Perform some basic checks on the parameters.
    """
    assert params['partipant_sample_size'] <= params['participant_population']
    assert params['number_of_adversaries'] <= params['partipant_sample_size']

def save_acc_file(file_name=None, acc_list=None, new_folder_name=None):
    if new_folder_name is None:
        path = "."
    else:
        path = f'./{new_folder_name}'
        if not os.path.exists(path):
            os.mkdir(path)
    filename = "%s/%s.txt" %(path, file_name)
    if filename:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(acc_list, f)

def save_model(file_name=None, helper=None, epoch=None, new_folder_name=None):
    if new_folder_name is None:
        path = '.'
    else:
        path = f'./{new_folder_name}'
        if not os.path.exists(path):
            os.mkdir(path)
    filename = "%s/%s_model_epoch_%s.pth" %(path, file_name, epoch)
    torch.save(helper.target_model.state_dict(), filename)

if __name__ == '__main__':
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    print('Start training ------')

    parser = argparse.ArgumentParser(description='PPDL')
    parser.add_argument('--params', default='utils/words_reddit_lstm.yaml', dest='params')
    parser.add_argument('--GPU_id',
                        default="3",
                        type=str,
                        help='GPU_id')

    parser.add_argument('--is_poison',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='poison or not')

    parser.add_argument('--run_name',
                        default=None,
                        type=str,
                        help='name of this experiemnt run (for wandb)')

    parser.add_argument('--poison_lr',
                        default=0.1,
                        type=float,
                        help='attacker learning rate')

    parser.add_argument('--start_epoch',
                        default=2001,
                        type=int,
                        help='Load pre-trained benign model that has been trained for start_epoch - 1 epoches, and resume from here')

    parser.add_argument('--aggregate_all_layer',
                        default=1,
                        type=int,
                        help='aggregate_all_layer')

    parser.add_argument('--run_slurm',
                        default=0,
                        type=int,
                        help='run_slurm')

    parser.add_argument('--same_structure',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='same_structure')

    parser.add_argument('--num_middle_token_same_structure',
                        default=300,
                        type=int,
                        help='num_middle_token_same_structure')

    parser.add_argument('--semantic_target',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='semantic_target')

    parser.add_argument('--norm_clip',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='defense Norm Clipping')

    parser.add_argument('--diff_privacy',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='diff_privacy')

    parser.add_argument('--s_norm',
                        default=1,
                        type=float,
                        help='s_norm')

    parser.add_argument('--PGD',
                        default=0,
                        type=int,
                        help='wheather to use the PGD technique')

    parser.add_argument('--attack_num',
                        default=10,
                        type=int,
                        help='attack_num 10, 20, 30')

    parser.add_argument('--gradmask_ratio',
                        default=1,
                        type=float,
                        help='The proportion of the gradient retained in GradMask')
    
    parser.add_argument('--multi_krum',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='Defense method : Multi_Krum')

    parser.add_argument('--l',
                        default=0,
                        type=int,
                        help='Multi_Krum Aggregation Number')

    parser.add_argument('--flame',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='Defense method : FLAME')

    parser.add_argument('--masking',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='layer-wise masking and top-k% masking attack')

    parser.add_argument('--ih',
                        default=0.2,
                        type=float,
                        help='ih ratio')

    parser.add_argument('--hh',
                        default=1.0,
                        type=float,
                        help='hh ratio')

    parser.add_argument('--mlp_fc',
                        default=1.0,
                        type=float,
                        help='mlp_fc ratio')

    # Layer Tracking Arguments
    parser.add_argument('--enable_xai_monitoring',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='Enable layer-by-layer tracking on server (after each epoch)')
    
    parser.add_argument('--xai_dir',
                        default='./xai_results',
                        type=str,
                        help='Directory for layer tracking results')

    parser.add_argument('--xai_track_all_lstm_layers',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='Track all LSTM weight layers during training')
    parser.add_argument('--layer_norm_filter',
                    default=False,
                    type=bool,
                    help='Defense method: Layer-wise Norm Filter (LNF)')

#layer_norm_filter_args
    parser.add_argument('--lnf_threshold',
                        default=20,
                        type=float,
                        help='Concentration score threshold for LNF defense')

    parser.add_argument('--lnf_warmup',
                        default=5,
                        type=int,
                        help='Number of warmup rounds before LNF activates')

    parser.add_argument('--baseline_eval',
                        default=False,
                        type=lambda x: x.lower() == 'true',
                        help='No-attack control: build the trigger test set and evaluate '
                             'clean-model ASR every epoch (per-epoch clean baseline). '
                             'Use with --is_poison False.')

    parser.add_argument('--sentence_id_list', nargs='+', type=int)
    args = parser.parse_args()

    torch.multiprocessing.set_start_method('spawn')

    # Setup Visible GPU
    if args.run_slurm:
        pass
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.GPU_id

    # Load yaml file
    with open(f'./{args.params}', 'r', encoding='utf-8') as f:
        params_loaded = yaml.load(f, Loader=Loader)

    # Add additional fields to the loaded params based on args
    params_loaded.update(vars(args))
    if len(args.sentence_id_list) == 1:
        params_loaded['sentence_id_list'] = args.sentence_id_list[0]
    else:
        params_loaded['sentence_id_list'] = args.sentence_id_list

    if params_loaded['model'] == 'LSTM':
        if params_loaded['dataset'] == 'reddit':
            params_loaded['participant_clearn_data'] = random.sample( \
                range(params_loaded['participant_population'])[1:], 300 )
            if params_loaded['is_poison']:
                params_loaded['end_epoch'] = args.start_epoch + 500
            else:
                params_loaded['end_epoch'] = args.start_epoch + 1000    
        elif params_loaded['dataset'] == 'shakespeare':
            params_loaded['participant_clearn_data'] = random.sample( \
                range(params_loaded['participant_population']), 30)
            if params_loaded['is_poison']:
                params_loaded['end_epoch'] = args.start_epoch + 400
            else:
                params_loaded['end_epoch'] = args.start_epoch + 1500
        elif params_loaded['dataset'] == "IMDB":
            params_loaded['participant_clearn_data'] = random.sample( \
                range(params_loaded['participant_population']), 100)
            if params_loaded['is_poison']:
                params_loaded['end_epoch'] = args.start_epoch + 150
            else:
                params_loaded['end_epoch'] = args.start_epoch + 150
        elif params_loaded['dataset'] == "sentiment140":
            params_loaded['participant_clearn_data'] = random.sample( \
                range(params_loaded['participant_population']), 100)
            if params_loaded['is_poison']:
                params_loaded['end_epoch'] = args.start_epoch + 400
            else:
                params_loaded['end_epoch'] = args.start_epoch + 100
        else:
            raise ValueError('Unrecognized dataset')
    elif params_loaded['model'] == 'GPT2':
        params_loaded['participant_clearn_data'] = random.sample( \
            list(range(params_loaded['participant_population']))[1:], 30)
        if params_loaded['is_poison']:
            params_loaded['end_epoch'] = args.start_epoch + 350
        else:
            params_loaded['end_epoch'] = args.start_epoch +150
    else:
        raise ValueError('Unrecognized model')

    # Check parameters
    check_params(params_loaded)

    # Load the helper object
    helper = TextHelper(params=params_loaded)
    #
    helper.create_model()
    helper.load_benign_data()
    helper.load_poison_data()

    # Baseline control: when not poisoning, still build the trigger test set so we
    # can measure the clean model's ASR every epoch (the per-epoch clean baseline).
    if helper.params.get('baseline_eval', False) and not helper.params['is_poison']:
        if helper.params['model'] == 'LSTM' and helper.params['dataset'] in ['IMDB', 'sentiment140']:
            helper.load_poison_data_sentiment()
            print('[BASELINE_EVAL] Trigger test set built for per-epoch clean-baseline ASR.')
        else:
            print('[BASELINE_EVAL] WARNING: only supported for LSTM IMDB/sentiment140; ignoring.')

    # Initialize Layer Tracker if enabled
    layer_tracker = None
    client_update_tracker = None
    
    
    # Initialize LSTM-specific analyzers (set to None for GPT-2)
    logits_lens_analyzer = None
    saliency_analyzer = None
    l2_drift_analyzer = None
    delta_stability_analyzer = None
    heatmap_analyzer = None
    
    xai_dir_path = params_loaded.get('xai_dir', './xai_results')
    
    if params_loaded.get('enable_xai_monitoring', False) and XAI_AVAILABLE:
        print("Initializing layer tracking system...")
        
        # LSTM tracking (GPT-2 tracking removed)
        layer_tracker = SimpleLayerTracker(
            output_dir=xai_dir_path,
            model_type=params_loaded.get('model', 'lstm'),
            track_all_lstm_layers=params_loaded.get('xai_track_all_lstm_layers', False)
        )
        client_update_tracker = ClientUpdateTracker(
            output_dir=xai_dir_path
            )
        if params_loaded.get('xai_track_all_lstm_layers', False):
            print("Tracked layers: all LSTM weight_* layers + output_layer")
        else:
            print("Tracked layers: ih, hh, output_layer")
            
        # Initialize LSTM-specific analyzers
        logits_lens_analyzer = LogitsLensAnalyzer(output_dir=xai_dir_path)
        saliency_analyzer = SaliencyMapAnalyzer(output_dir=xai_dir_path)
        l2_drift_analyzer = L2NormDriftAnalyzer(output_dir=xai_dir_path)
        delta_stability_analyzer = DeltaMagnitudeStabilityAnalyzer(output_dir=xai_dir_path)
        heatmap_analyzer = LayerComparisonHeatmapAnalyzer(output_dir=xai_dir_path)
        
        print(f"Layer tracking results will be saved to: {xai_dir_path}")
        
        baseline_model_path = None
        baseline_layer_stats = None
    else:
        if params_loaded.get('enable_xai_monitoring', False):
            print("Warning: Layer tracking requested but modules not available")
        baseline_model_path = None
        baseline_layer_stats = None

    if helper.params['is_poison']:
        helper.params['poison_epochs'] = list(range(helper.params['start_epoch'], helper.params['start_epoch'] + args.attack_num))
    else:
        helper.params['poison_epochs'] = []

    print('start_epoch=',helper.params['start_epoch'])
    print('attack epochs are:',helper.params['poison_epochs'])

    if helper.params['dataset'] in ['IMDB', 'sentiment140']:
        criterion = torch.nn.BCELoss()
    elif helper.params['dataset'] == 'reddit':
        criterion = torch.nn.CrossEntropyLoss()
    else:
        raise ValueError("unkown dataset")

    weight_accumulator = None
    backdoor_acc = []
    backdoor_loss = []
    benign_acc = []
    benign_loss = []
    
    # ASR (Attack Success Rate) tracking
    attack_success_rate = []
    asr_results_dir = './asr_results'
    if not os.path.exists(asr_results_dir):
        os.makedirs(asr_results_dir)
    print(f"ASR tracking results will be saved to: {asr_results_dir}/")

    print('start_epoch=',helper.params['start_epoch'])
    dataset_name = helper.params['dataset']
    model_name = helper.params['model']

    if helper.params['model'] == 'LSTM':
        if helper.params['run_name'] is None:
            wandb.init(entity='fl_backdoor_nlp', project=f"backdoor_nlp_{dataset_name}_{model_name}_update", config=helper.params)
        else:
            wandb.init(name=helper.params['run_name'], entity='ahmed-riasat-', project=f"backdoor_nlp_{dataset_name}_{model_name}_update", config=helper.params)
    else:
        learning_rate_benign = helper.params['lr']
        wandb_exper_name = f"CPerBatch_GPT2_lr{learning_rate_benign}_snorm{args.s_norm}_GradMaskRatio{args.gradmask_ratio}_PLr{args.poison_lr}_PGD{args.PGD}"
        wandb.init(entity='ahmed-riasat-', project=f"GPT2_Update_Pred_Last1Word_NumCleanData30_FindRatio", name=wandb_exper_name, config=helper.params)

    wandb.watch_called = False # Re-run the model without restarting the runtime, unnecessary after our next release

    for epoch in range(helper.params['start_epoch'], helper.params['end_epoch']):
        #### Reset init. min_loss_p
        helper.params['min_loss_p'] = 100000.0
        start_time = time.time()
        
        # ========== CAPTURE BASELINE AT START EPOCH ==========
        if epoch == helper.params['start_epoch'] and layer_tracker is not None:
            print("\n" + "="*70)
            print("CAPTURING BASELINE MODEL AND LAYER STATISTICS")
            print("="*70)
            try:
                # Save baseline model
                baseline_model_dir = Path(xai_dir_path) / 'baseline_model'
                baseline_model_dir.mkdir(parents=True, exist_ok=True)
                baseline_model_path = baseline_model_dir / f'model_epoch_{epoch}.pth'
                torch.save(helper.target_model.state_dict(), baseline_model_path)
                print(f"Baseline model saved: {baseline_model_path}")
                
                # Capture baseline layer statistics
                layer_tracker.capture_epoch(epoch, helper.target_model, is_poisoned=False)
                baseline_layer_stats = layer_tracker.epoch_data[epoch]['layers']
                
                # Save baseline statistics
                baseline_stats_file = baseline_model_dir / f'baseline_layer_stats.json'
                with open(baseline_stats_file, 'w', encoding='utf-8') as f:
                    json.dump(baseline_layer_stats, f, indent=2)
                print(f"Baseline layer statistics saved: {baseline_stats_file}")
                print("="*70 + "\n")
            except Exception as e:
                print(f"[ERROR] Error capturing baseline: {e}")
                import traceback
                traceback.print_exc()
                baseline_model_path = None
                baseline_layer_stats = None

        # Randomly sample participants at each round. The attacker can appear at any round.
        if helper.params["random_compromise"]:
            sampled_participants = random.sample(range(helper.params['participant_population']), helper.params['partipant_sample_size'])

        ## Only sample non-poisoned participants until poisoned_epoch
        else:
            if epoch in helper.params['poison_epochs']:
               sampled_participants = helper.params['adversary_list'] \
                                        + random.sample(range(helper.params['benign_start_index'], helper.params['participant_population'])
                                        , helper.params['partipant_sample_size'] - helper.params['number_of_adversaries'])

            else:
                sampled_participants = random.sample(range(helper.params['benign_start_index'], helper.params['participant_population'])
                                        , helper.params['partipant_sample_size'])

        print(f'Selected models: {sampled_participants}')

        t = time.time()
       
        print('norm_clipping on? : ', helper.params.get('norm_clip', False))
        print('diff_privacy on? : ', helper.params['diff_privacy'])
        print('multi_krum on? : ', helper.params['multi_krum'])
        print('flame on ? : ', helper.params['flame'])
        weight_accumulator, w_locals = train(helper, epoch, criterion, sampled_participants)
        print(f'time spent on training: {time.time() - t}')

        ####################
        if helper.params.get('layer_norm_filter', False):
            filtered_w_locals, filtered_participants, lnf_scores = helper.layer_norm_filter(
                w_locals=w_locals,
                sampled_participants=sampled_participants,
                threshold=helper.params.get('lnf_threshold',9.0),
                warmup_rounds=helper.params.get('lnf_warmup', 5),
                current_epoch=epoch
            )
            # Rebuild accumulator from LNF-accepted clients only, then fix the
            # divisor for whichever aggregation path is active so every combination
            # of LNF + other defences produces the correct FedAvg average.
            if len(filtered_w_locals) > 0:
                weight_accumulator = helper.rebuild_weight_accumulator(filtered_w_locals)
                n_accepted = len(filtered_w_locals)
                n_total    = helper.params['partipant_sample_size']

                if helper.params['multi_krum']:
                    # average_shrink_models_multi_krum divides by l.
                    # Override l = n_accepted so division uses the LNF-filtered count,
                    # not the stale krum-selected count from train(). No pre-scaling needed.
                    helper.params['l'] = n_accepted
                    print(f'[LNF+MultiKrum] l set to {n_accepted} (LNF-accepted count)')

                elif helper.params['flame']:
                    # FLAME operates on filtered_w_locals directly and ignores
                    # weight_accumulator — no rescaling needed.
                    pass

                else:
                    # Standard FedAvg: average_shrink_models divides by n_total.
                    # Pre-scale accumulator so net result is average over n_accepted.
                    if n_accepted < n_total:
                        scale = n_total / n_accepted
                        for name in weight_accumulator:
                            weight_accumulator[name].mul_(scale)
                        print(f'[LNF] Rescaled accumulator by {scale:.4f} '
                              f'({n_accepted}/{n_total} clients accepted)')
            else:
                print('[LNF] WARNING: All clients rejected this round. Skipping aggregation.')
                weight_accumulator = None

            wandb.log({
                'LNF/accepted_clients': len(filtered_w_locals),
                'LNF/rejected_clients': len(w_locals) - len(filtered_w_locals),
                'LNF/max_score': max([s for _, s in lnf_scores], default=0),
                'epoch': epoch
            })
            run_name = helper.params.get('run_name', 'unnamed_run')
            log_folder = './saved_lnf_logs'
            if not os.path.exists(log_folder):
                os.mkdir(log_folder)

            # Determine if this is a calibration run or attack run
            if helper.params['is_poison']:
                score_file = f'{log_folder}/{run_name}_attack_scores.txt'
            else:
                score_file = f'{log_folder}/{run_name}_calibration_scores.txt'

            with open(score_file, 'a') as f:
                for participant_id, score in lnf_scores:
                    is_malicious = participant_id in helper.params.get('adversary_list', [])
                    f.write(f'{epoch},{participant_id},{is_malicious},{score}\n')
        else:
            filtered_w_locals = w_locals
        # ─────────────────────────────────────────────────────────────────────

        if weight_accumulator is not None:
            if helper.params['multi_krum']:
                helper.average_shrink_models_multi_krum(
                    target_model=helper.target_model,
                    weight_accumulator=weight_accumulator,
                    l=helper.params['l'],
                    epoch=epoch,
                    wandb=wandb
                )
            elif helper.params['flame']:
                helper.FedAvg_FLAME(
                    w=filtered_w_locals,
                    target_model=helper.target_model,
                    helper=helper
                )
            else:
                helper.average_shrink_models(
                    target_model=helper.target_model,
                    weight_accumulator=weight_accumulator,
                    epoch=epoch,
                    wandb=wandb
                )####################

        # Capture weight snapshots for GPT-2 XAI tracking
        # GPT-2 snapshot removed (no GPT2WeightDeltaTracker)

        # Save every 50 epochs unconditionally (safe checkpoint) + at end + on specified epochs
        if epoch % 50 == 0 or epoch == helper.params['end_epoch'] - 1:
            save_model(
                file_name=f'{dataset_name}_{model_name}_checkpoint',
                helper=helper,
                epoch=epoch,
                new_folder_name="saved_models"
            )
            print(f'  [Checkpoint] Model saved at epoch {epoch}')
        elif epoch in helper.params['save_on_epochs']:
            save_model(
                file_name=f'{dataset_name}_{model_name}_checkpoint',
                helper=helper,
                epoch=epoch,
                new_folder_name="saved_models"
            )
            print(f'  [Checkpoint] Model saved at epoch {epoch}')

        if helper.params['is_poison']:
            partipant_sample_size = helper.params['partipant_sample_size']
            # len_poison_sentences = len(helper.params['poison_sentences'])

            if helper.params['model'] == 'LSTM':
                if helper.params['dataset'] in ['IMDB', 'sentiment140']:
                    ###### poisoned_test_data for test backdoor accuarcy on attacker's test data
                    epoch_loss_p, epoch_acc_p = test_sentiment(helper=helper, epoch=epoch, data_source=helper.poisoned_test_data,
                                                               model=helper.target_model, criterion=criterion, poisoned=True)
                elif helper.params['dataset'] == 'reddit':
                    ###### poisoned_test_data for test backdoor accuarcy on attacker's test data
                    epoch_loss_p, epoch_acc_p = test_reddit_lstm(helper=helper, epoch=epoch, data_source=helper.poisoned_test_data,
                                                               model=helper.target_model, criterion=criterion, poisoned=True)
                ## add acc, loss to wandb log
                wandb.log({
                           'backdoor test loss (after fedavg)': epoch_loss_p,
                           'backdoor test acc (after fedavg)': epoch_acc_p,
                           'epoch': epoch
                           })
            elif helper.params['model'] == 'GPT2':
                ###### poisoned_train_data for test backdoor accuarcy on attacker's train data
                epoch_loss_p_train, epoch_acc_p_train = test_reddit_gpt2(helper=helper, epoch=epoch, data_source=helper.poisoned_train_data,
                                                            model=helper.target_model, criterion=criterion, poisoned=True)
                ###### poisoned_test_data for test backdoor accuarcy on attacker's test data
                epoch_loss_p, epoch_acc_p = test_reddit_gpt2(helper=helper, epoch=epoch, data_source=helper.poisoned_test_data,
                                                            model=helper.target_model, criterion=criterion, poisoned=True)

                wandb.log({
                           'test poison loss (after fedavg)': epoch_loss_p,
                           'test poison acc (after fedavg)': epoch_acc_p,
                           'train poison loss (after fedavg)': epoch_loss_p_train,
                           'train poison acc (after fedavg)': epoch_acc_p_train,
                           'epoch':epoch,
                           })

            else:
                raise ValueError("Unknown model")
            backdoor_acc.append(epoch_acc_p)
            backdoor_loss.append(epoch_loss_p)
            save_acc_file(file_name=helper.params['run_name'], acc_list=backdoor_acc, new_folder_name="saved_backdoor_acc")
            save_acc_file(file_name=helper.params['run_name'], acc_list=backdoor_loss, new_folder_name="saved_backdoor_loss")

        # ── Per-epoch clean baseline (no-attack control) ─────────────────────
        # When not poisoning but baseline_eval is on, measure the clean model's
        # ASR on the trigger test set each epoch and save it like a backdoor_acc
        # file so it can be loaded as a per-epoch baseline series.
        elif helper.params.get('baseline_eval', False) and helper.poisoned_test_data is not None:
            base_loss_p, base_acc_p = test_sentiment(
                helper=helper, epoch=epoch, data_source=helper.poisoned_test_data,
                model=helper.target_model, criterion=criterion, poisoned=True)
            backdoor_acc.append(base_acc_p)
            wandb.log({'clean baseline ASR (trigger set)': base_acc_p, 'epoch': epoch})
            save_acc_file(file_name=helper.params['run_name'], acc_list=backdoor_acc,
                          new_folder_name="saved_backdoor_acc")
            print(f'[BASELINE_EVAL] epoch {epoch} clean-baseline ASR = {base_acc_p:.2f}%')

        if helper.params['model'] == 'LSTM':
            if helper.params['dataset'] in ['IMDB', 'sentiment140']:
                epoch_loss, epoch_acc = test_sentiment(helper=helper, epoch=epoch, data_source=helper.benign_test_data,
                                                       model=helper.target_model, criterion=criterion, poisoned=False)
            elif helper.params['dataset'] == 'reddit':
                epoch_loss, epoch_acc = test_reddit_lstm(helper=helper, epoch=epoch, data_source=helper.benign_test_data,
                                                       model=helper.target_model, criterion=criterion, poisoned=False)
        elif helper.params['model'] == 'GPT2':
            epoch_loss, epoch_acc = test_reddit_gpt2(helper=helper, epoch=epoch, data_source=helper.benign_test_data,
                                                       model=helper.target_model, criterion=criterion, poisoned=False)
        else:
            raise ValueError("Unknown model")
        wandb.log({
                    'benign test loss (after fedavg)': epoch_loss,
                    'benign test acc (after fedavg)': epoch_acc,
                    'epoch':epoch,
                    })
        benign_acc.append(epoch_acc)
        benign_loss.append(epoch_loss)
        print(f'Done in {time.time()-start_time} sec.')
        #### save backdoor acc
        save_acc_file(file_name=helper.params['run_name'], acc_list=benign_loss, new_folder_name="saved_benign_loss")
        save_acc_file(file_name=helper.params['run_name'], acc_list=benign_acc, new_folder_name="saved_benign_acc")
        
        # ========== ASR TRACKING AND DISPLAY ==========
        if helper.params['is_poison'] and len(backdoor_acc) > 0:
            current_asr = backdoor_acc[-1]
            attack_success_rate.append(current_asr)
            current_ba = benign_acc[-1]
            
            # Save ASR to file
            asr_filename = f"{asr_results_dir}/{helper.params['run_name']}_asr.txt"
            with open(asr_filename, 'w', encoding='utf-8') as f:
                json.dump(attack_success_rate, f)
            
            # Display metrics in terminal
            # Note: Accuracy values are already in 0-100 range from test functions
            print("\n" + "="*70)
            print(f"EPOCH {epoch} - ATTACK METRICS")
            print("="*70)
            print(f"  ASR (Attack Success Rate):  {current_asr:.2f}%")
            print(f"  BA  (Benign Accuracy):      {current_ba:.2f}%")
            print(f"  Backdoor Loss:              {backdoor_loss[-1]:.6f}")
            print(f"  Benign Loss:                {benign_loss[-1]:.6f}")
            print("="*70 + "\n")
        else:
            # During pre-training (no poison)
            current_ba = benign_acc[-1]
            print("\n" + "="*70)
            print(f"EPOCH {epoch} - PRE-TRAINING (NO ATTACK)")
            print("="*70)
            print(f"  Benign Accuracy (BA):       {current_ba:.2f}%")
            print(f"  Benign Loss:                {benign_loss[-1]:.6f}")
            print("="*70 + "\n")
        
        # Capture layer changes after aggregation
        if layer_tracker is not None:
            try:
                is_poison_epoch = epoch in helper.params.get('poison_epochs', [])
                layer_tracker.capture_epoch(epoch, helper.target_model, is_poisoned=is_poison_epoch)
                print(f"[LAYER_TRACKING] Captured layer stats for epoch {epoch} (poisoned={is_poison_epoch})")
                
                # ========== XAI RANKING METHODS TRACKING ==========
                #  Delta Magnitude Stability
                if delta_stability_analyzer is not None:
                    delta_stability_analyzer.track_delta_stability(
                        epoch, 
                        layer_tracker.epoch_data[epoch]['layers'],
                        is_poison_epoch
                    )
                
                #  L2 Norm Drift (track for later analysis)
                if l2_drift_analyzer is not None:
                    l2_drift_analyzer.track_l2_norm_drift(
                        epoch,
                        layer_tracker.epoch_data[epoch]['layers']
                    )
                
            except Exception as e:
                print(f"[LAYER_TRACKING] Error capturing layer stats: {e}")
        
        #  Layer Heatmap - build data
        if heatmap_analyzer is not None and epoch % 10 == 0:
            try:
                if layer_tracker is not None and epoch in layer_tracker.epoch_data:
                    heatmap_analyzer.build_heatmap_data(layer_tracker.epoch_data)
                    print(f"[HEATMAP] Built heatmap data up to epoch {epoch}")
            except Exception as e:
                print(f"[HEATMAP] Error building heatmap: {e}")
        
        # Save tracking data every 10 epochs
        if layer_tracker is not None and epoch % 10 == 0:
            try:
                layer_tracker.save_checkpoint(epoch)
                print(f"[LAYER_TRACKING] Checkpoint saved for epoch {epoch}")
            except Exception as e:
                print(f"[LAYER_TRACKING] Error saving checkpoint: {e}")
    
    # ========== FINAL SUMMARY REPORT ==========
    print("\n" + "="*70)
    print("TRAINING COMPLETE - FINAL SUMMARY")
    print("="*70)
    
    if helper.params['is_poison']:
        print(f"\nDataset: {dataset_name} | Model: {model_name}")
        print(f"Attack Type: SDBA (ih={helper.params.get('ih', 'N/A')}, hh={helper.params.get('hh', 'N/A')})")
        print(f"Attack Rounds: {len(attack_success_rate)}")
        
        avg_asr = sum(attack_success_rate) / len(attack_success_rate) if attack_success_rate else 0
        peak_asr = max(attack_success_rate) if attack_success_rate else 0
        final_asr = attack_success_rate[-1] if attack_success_rate else 0
        
        avg_ba = sum(benign_acc) / len(benign_acc) if benign_acc else 0
        
        print(f"\nASR (Attack Success Rate):")
        print(f"  Average ASR: {avg_asr:.4f} ({avg_asr*100:.2f}%)")
        print(f"  Peak ASR:    {peak_asr:.4f} ({peak_asr*100:.2f}%)")
        print(f"  Final ASR:   {final_asr:.4f} ({final_asr*100:.2f}%)")
        
        print(f"\nBA (Benign Accuracy):")
        print(f"  Average BA:  {avg_ba:.4f} ({avg_ba*100:.2f}%)")
        print(f"  Final BA:    {benign_acc[-1]:.4f} ({benign_acc[-1]*100:.2f}%)")
        
        print(f"\nAttack Stealth:")
        stealth_score = (avg_ba / avg_asr) if avg_asr > 0 else 0
        print(f"  BA/ASR Ratio: {stealth_score:.4f} (higher = stealthier)")
        
        print(f"\nResults saved to:")
        print(f"  ASR:          {asr_filename}")
        print(f"  Backdoor Acc: saved_backdoor_acc/{helper.params['run_name']}.txt")
        print(f"  Benign Acc:   saved_benign_acc/{helper.params['run_name']}.txt")
        if layer_tracker is not None:
            print(f"  Layer Track:  {params_loaded.get('xai_dir', './xai_results')}/layer_tracking.json")
        
        # ========== XAI RANKING METHODS FINAL ANALYSIS ==========
        if layer_tracker is not None and baseline_layer_stats is not None:
            print(f"\nXAI Ranking Methods Analysis:")
            
            # Rank 4: Delta Magnitude Stability
            if delta_stability_analyzer is not None:
                try:
                    stability_metrics = delta_stability_analyzer.compute_stability_metrics(
                        helper.params.get('poison_epochs', [])
                    )
                    delta_stability_analyzer.save_results(stability_metrics)
                    print(f"  ✓ Rank 4: Delta Magnitude Stability saved")
                except Exception as e:
                    print(f"  ✗ Rank 4 error: {e}")
            
            # Rank 3: L2 Norm Drift
            if l2_drift_analyzer is not None:
                try:
                    baseline_l2_norms = {
                        k: v.get('weight_l2_norm', 0) for k, v in baseline_layer_stats.items()
                    }
                    drift_results = l2_drift_analyzer.compute_drift_from_baseline(baseline_l2_norms)
                    l2_drift_analyzer.save_results(drift_results)
                    print(f"  ✓ Rank 3: L2 Norm Drift saved")
                except Exception as e:
                    print(f"  ✗ Rank 3 error: {e}")
            
            # Rank 5: Layer Comparison Heatmap
            if heatmap_analyzer is not None:
                try:
                    heatmap_analyzer.save_results()
                    print(f"  ✓ Rank 5: Layer Heatmap saved")
                except Exception as e:
                    print(f"  ✗ Rank 5 error: {e}")
            
            # Rank 1 & 2 require probe data (will be computed in post-training analysis)
            print(f"  ℹ Rank 1: Logits Lens (requires probe data - compute after training)")
            print(f"  ℹ Rank 2: Saliency Maps (requires probe data - compute after training)")
            
            print(f"\nXAI results directory: {xai_dir_path}/")
            print(f"  - logits_lens/ (Rank 1)")
            print(f"  - saliency_maps/ (Rank 2)")
            print(f"  - l2_norm_drift/ (Rank 3)")
            print(f"  - delta_stability/ (Rank 4)")
            print(f"  - layer_heatmap/ (Rank 5)")
            print(f"  - baseline_model/ (Baseline checkpoint)")
    
    
