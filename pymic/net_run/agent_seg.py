# -*- coding: utf-8 -*-
from __future__ import print_function, division
import copy
import os
import time
import logging
import scipy
import torch
import torchvision.transforms as transforms
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from datetime import datetime
from random import random
from torch.optim import lr_scheduler
from tensorboardX import SummaryWriter
from pymic.io.image_read_write import save_nd_array_as_image
from pymic.io.nifty_dataset import NiftyDataset
from pymic.net.net_dict_seg import SegNetDict
from pymic.net.multi_net import MultiNet
from pymic.net_run.agent_abstract import NetRunAgent
from pymic.net_run.infer_func import Inferer
from pymic.loss.loss_dict_seg import SegLossDict
from pymic.loss.seg.combined import CombinedLoss
from pymic.loss.seg.deep_sup import DeepSuperviseLoss
from pymic.loss.seg.util import get_soft_label
from pymic.loss.seg.util import reshape_prediction_and_ground_truth
from pymic.loss.seg.util import get_classwise_dice
from pymic.transform.trans_dict import TransformDict
from pymic.util.post_process import PostProcessDict
from pymic.util.image_process import convert_label
from pymic.util.general import mixup, tensor_shape_match
from pymic.util.path_utils import directory_name, portable_basename, flatten_path, manifest_path, split_image_extension

class SegmentationAgent(NetRunAgent):
    def __init__(self, config, stage = 'train'):
        super(SegmentationAgent, self).__init__(config, stage)
        self.transform_dict   = TransformDict
        self.net_dict         = SegNetDict
        self.postprocess_dict = PostProcessDict
        self.postprocessor    = None

    def get_transform_names_and_parameters(self, stage):
        """
        Get a list of transform objects for creating a dataset
        """
        assert(stage in ['train', 'valid', 'test'])
        transform_key = stage +  '_transform'
        trans_names  = self.config['dataset'][transform_key]
        trans_params = self.config['dataset']
        trans_params['task'] = self.task_type
        return trans_names, trans_params

    def get_data_transform_list(self, trans_names, trans_params):
        transform_list  = []
        if(trans_names is not None and len(trans_names) > 0):
            for name in trans_names:
                if(name not in self.transform_dict):
                    raise(ValueError("Undefined transform {0:}".format(name))) 
                one_transform = self.transform_dict[name](trans_params)
                transform_list.append(one_transform)
        return transform_list
        
    def get_stage_dataset_from_config(self, stage):
        trans_names, trans_params = self.get_transform_names_and_parameters(stage)
        transform_list = self.get_data_transform_list(trans_names, trans_params)
        data_transform = transforms.Compose(transform_list)

        csv_file  = self.config['dataset'].get(stage + '_csv', None)
        if(stage == 'test'):
            with_label = False 
            self.test_transforms = transform_list
        else:
            with_label = self.config['dataset'].get(stage + '_label', True)
        modal_num  = self.config['dataset'].get('modal_num', 1)
        allow_miss = self.config['dataset'].get('allow_missing_modal', False)
        stage_dir  = self.config['dataset'].get('train_dir', None)
        stage_dim  = self.config['dataset'].get('train_dim', 3)
        stage_lab_key = self.config['dataset'].get('train_label_key', 'label')
        if(stage == 'valid'): # and "valid_dir" in self.config['dataset']):
            stage_dir = self.config['dataset'].get('valid_dir', stage_dir)
            stage_dim = self.config['dataset'].get('valid_dim', stage_dim)
            stage_lab_key = self.config['dataset'].get('valid_label_key', 'label')
        if(stage == 'test'): # and "test_dir" in self.config['dataset']):
            stage_dir = self.config['dataset'].get('test_dir', stage_dir)
            stage_dim = self.config['dataset'].get('test_dim', stage_dim)
            stage_lab_key = self.config['dataset'].get('test_label_key', 'label')
        logging.info("Creating dataset for {0:}".format(stage))
        dataset  = NiftyDataset(root_dir  = stage_dir,
                                csv_file  = csv_file,
                                modal_num = modal_num,
                                image_dim = stage_dim,
                                allow_missing_modal = allow_miss,
                                label_key = stage_lab_key,
                                transform = data_transform, 
                                task = self.task_type)
        return dataset

    def create_network(self):
        if(self.net is None):
            net_name = self.config['network']['net_type']
            if(isinstance(net_name, (tuple, list))):
                self.net = MultiNet(self.net_dict, self.config['network'])
            else:
                if(net_name not in self.net_dict):
                    raise ValueError("Undefined network {0:}".format(net_name))
                self.net = self.net_dict[net_name](self.config['network'])
        if(self.tensor_type == 'float'):
            self.net.float()
        else:
            self.net.double()
        if(hasattr(self.net, "set_stage")):
            self.net.set_stage(self.stage)
        param_number = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        logging.info('parameter number {0:}'.format(param_number))

    def get_parameters_to_update(self):
        if hasattr(self.net, "get_parameters_to_update"):
            params = self.net.get_parameters_to_update()
        else:
            params = self.net.parameters()
        return params


    def create_loss_calculator(self):
        if(self.loss_dict is None):
            self.loss_dict = SegLossDict
        loss_name = self.config['training']['loss_type']
        if isinstance(loss_name, (list, tuple)):
            base_loss = CombinedLoss(self.config['training'], self.loss_dict)
        elif (loss_name not in self.loss_dict):
            raise ValueError("Undefined loss function {0:}".format(loss_name))
        else:
            base_loss = self.loss_dict[loss_name](self.config['training'])
        if(self.config['training'].get('deep_supervise', False)):
            weight = self.config['training'].get('deep_supervise_weight', None)
            mode   = self.config['training'].get('deep_supervise_mode', 2)
            params = {'deep_supervise_weight': weight, 
                      'deep_supervise_mode': mode, 
                      'base_loss':base_loss}
            self.loss_calculator = DeepSuperviseLoss(params)
        else:
            self.loss_calculator = base_loss
                
    def get_loss_value(self, data, pred, gt, param = None):
        loss_input_dict = {'prediction':pred, 'ground_truth': gt}
        if(isinstance(pred, tuple) or isinstance(pred, list)):
            device = pred[0].device
        else:
            device = pred.device
        pixel_weight = data.get('pixel_weight', None) 
        if(pixel_weight is not None):
            loss_input_dict['pixel_weight'] = pixel_weight.to(device)

        class_weight = self.config['training'].get('class_weight', None)
        if(class_weight is not None):
            class_num = self.config['network']['class_num']
            assert(len(class_weight) == class_num)
            class_weight = torch.from_numpy(np.asarray(class_weight))
            class_weight = self.convert_tensor_type(class_weight)
            loss_input_dict['class_weight'] = class_weight.to(device)
        loss_value = self.loss_calculator(loss_input_dict)
        return loss_value

    def training(self):
        class_num   = self.config['network']['class_num']
        iter_valid  = self.config['training']['iter_valid']
        mixup_prob  = self.config['training'].get('mixup_probability', 0.0)
        dice_interval = self.config['training'].get('train_dice_interval', 1)
        if not isinstance(dice_interval, int) or dice_interval < 1:
            raise ValueError("train_dice_interval must be a positive integer")
        train_loss  = 0
        train_dice_sum = None
        dice_count = 0
        data_time, gpu_time, loss_time, back_time = 0, 0, 0, 0
        self.net.train()
        for it in range(iter_valid):
            t0 = time.time()
            try:
                data = next(self.trainIter)
            except StopIteration:
                self.trainIter = iter(self.train_loader)
                data = next(self.trainIter)
            t1 = time.time()
            inputs      = self.convert_tensor_type(data['image'])
            labels_prob = self.convert_tensor_type(data['label_prob'])                 
            if(mixup_prob > 0 and random() < mixup_prob):
                inputs, labels_prob = mixup(inputs, labels_prob) 
                   
            # for debug
            # print("current iteration", it)
            # if(it > 10):
            #     break
            # for i in range(inputs.shape[0]):
            #     image_i = inputs[i][0]
            #     # label_i = labels_prob[i][1]
            #     label_i = np.argmax(labels_prob[i], axis = 0)
            #     # pixw_i  = pix_w[i][0]
            #     print(image_i.shape, label_i.shape)
            #     image_name = "temp/image_{0:}_{1:}.nii.gz".format(it, i)
            #     label_name = "temp/label_{0:}_{1:}.nii.gz".format(it, i)
            #     # weight_name= "temp/weight_{0:}_{1:}.nii.gz".format(it, i)
            #     save_nd_array_as_image(image_i, image_name, reference_name = None)
            #     save_nd_array_as_image(label_i, label_name, reference_name = None)
            #     # save_nd_array_as_image(pixw_i, weight_name, reference_name = None)
            # continue
            

            inputs = inputs.to(self.device, non_blocking=True)
            labels_prob = labels_prob.to(self.device, non_blocking=True)

            # zero the parameter gradients
            self.optimizer.zero_grad()
                
            # forward + backward + optimize
            outputs = self.net(inputs)
            t2 = time.time()
            loss = self.get_loss_value(data, outputs, labels_prob)
            t3 = time.time()
            loss.backward()
            t4 = time.time()
            self.optimizer.step()
            train_loss = train_loss + loss.detach()
            if it % dice_interval == 0:
                with torch.no_grad():
                    pred = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
                    outputs_argmax = torch.argmax(pred, dim=1, keepdim=True)
                    soft_out = get_soft_label(outputs_argmax, class_num, self.tensor_type)
                    soft_out, target = reshape_prediction_and_ground_truth(soft_out, labels_prob)
                    dice = get_classwise_dice(soft_out, target)
                    train_dice_sum = dice if train_dice_sum is None else train_dice_sum + dice
                    dice_count += 1

            data_time = data_time + t1 - t0 
            gpu_time  = gpu_time  + t2 - t1
            loss_time = loss_time + t3 - t2
            back_time = back_time + t4 - t3
        train_avg_loss = (train_loss / iter_valid).item()
        train_cls_dice = (train_dice_sum / dice_count).cpu().numpy()
        train_avg_dice = train_cls_dice[1:].mean()

        train_scalers = {'loss': train_avg_loss, 'avg_fg_dice':train_avg_dice,\
            'class_dice': train_cls_dice, 
            'data_time': data_time, 'forward_time':gpu_time, 
            'loss_time':loss_time, 'backward_time':back_time}
        return train_scalers
        
    def validation(self):
        if(self.valid_loader is None):
            return None
        class_num = self.config['network']['class_num']
        if(self.inferer is None):
            infer_cfg = {}
            infer_cfg['class_num'] = class_num
            infer_cfg['sliding_window_enable'] = self.config['testing'].get('sliding_window_enable', False)
            if(infer_cfg['sliding_window_enable']):
                patch_size = self.config['dataset'].get('patch_size', None)
                if(patch_size is None):
                    patch_size = self.config['testing']['sliding_window_size']
                infer_cfg['sliding_window_size']   = patch_size
                infer_cfg['sliding_window_stride'] = [i//2 for i in patch_size]
            self.inferer = Inferer(infer_cfg)
        
        valid_loss_list = []
        valid_dice_list = []
        validIter  = iter(self.valid_loader)
        with torch.no_grad():
            self.net.eval()
            for data in validIter:
                inputs      = self.convert_tensor_type(data['image'])
                if('label_prob' not in data):
                    raise ValueError("label_prob is not found in validation data, make sure" + 
                        "that LabelToProbability is used in valid_transform.")
                labels_prob = self.convert_tensor_type(data['label_prob'])
                inputs, labels_prob  = inputs.to(self.device, non_blocking=True), labels_prob.to(self.device, non_blocking=True)
                batch_n = inputs.shape[0]
                outputs = self.inferer.run(self.net, inputs)

                # The tensors are on CPU when calculating loss for validation data
                loss = self.get_loss_value(data, outputs, labels_prob)
                valid_loss_list.append(loss.item())

                if(isinstance(outputs, tuple) or isinstance(outputs, list)):
                    outputs = outputs[0] 
                outputs_argmax = torch.argmax(outputs, dim = 1, keepdim = True)
                soft_out  = get_soft_label(outputs_argmax, class_num, self.tensor_type)
                for i in range(batch_n):
                    soft_out_i, labels_prob_i = reshape_prediction_and_ground_truth(\
                        soft_out[i:i+1], labels_prob[i:i+1])
                    temp_dice = get_classwise_dice(soft_out_i, labels_prob_i)
                    valid_dice_list.append(temp_dice.cpu().numpy())

        valid_avg_loss = np.asarray(valid_loss_list).mean()
        valid_cls_dice = np.asarray(valid_dice_list).mean(axis = 0)
        valid_avg_dice = valid_cls_dice[1:].mean()
        valid_scalers = {'loss': valid_avg_loss, 'avg_fg_dice': valid_avg_dice,\
            'class_dice': valid_cls_dice}
        return valid_scalers

    def write_scalars(self, train_scalars, valid_scalars, lr_value, glob_it):
        loss_scalar ={'train':train_scalars['loss']}
        dice_scalar ={'train':train_scalars['avg_fg_dice']}
        if(valid_scalars is not None):
            loss_scalar['valid'] = valid_scalars['loss']
            dice_scalar['valid'] = valid_scalars['avg_fg_dice']
        self.summ_writer.add_scalars('loss', loss_scalar, glob_it)
        self.summ_writer.add_scalars('dice', dice_scalar, glob_it)
        self.summ_writer.add_scalars('lr', {"lr": lr_value}, glob_it)
        class_num = self.config['network']['class_num']
        for c in range(class_num):
            cls_dice_scalar = {'train':train_scalars['class_dice'][c]}
            if(valid_scalars is not None):
                cls_dice_scalar['valid'] = valid_scalars['class_dice'][c]
            self.summ_writer.add_scalars('class_{0:}_dice'.format(c), cls_dice_scalar, glob_it)
       
        logging.info('train loss {0:.4f}, avg foreground dice {1:.4f} '.format(
            train_scalars['loss'], train_scalars['avg_fg_dice']) + "[" + \
            ' '.join("{0:.4f}".format(x) for x in train_scalars['class_dice']) + "]")        
        if(valid_scalars is not None):
            logging.info('valid loss {0:.4f}, avg foreground dice {1:.4f} '.format(
                valid_scalars['loss'], valid_scalars['avg_fg_dice']) + "[" + \
                ' '.join("{0:.4f}".format(x) for x in valid_scalars['class_dice']) + "]")      
        logging.info("data: {0:.2f}s, forward: {1:.2f}s, loss: {2:.2f}s, backward: {3:.2f}s".format(
                train_scalars['data_time'], train_scalars['forward_time'], 
                train_scalars['loss_time'], train_scalars['backward_time']))  

    def load_pretrained_weights(self, network, pretrained_dict, device_ids):
        if(len(device_ids) > 1):
            if(hasattr(network.module, "get_parameters_to_load")):
                model_dict = network.module.get_parameters_to_load()
            else:
                model_dict = network.module.state_dict()
        else:
            if(hasattr(network, "get_parameters_to_load")):
                model_dict = network.get_parameters_to_load()
            else:
                model_dict = network.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if \
            k in model_dict and tensor_shape_match(pretrained_dict[k], model_dict[k])}
        logging.info("Initializing the following parameters with pre-trained model")
        for k in pretrained_dict:
            logging.info(k)
        if (len(device_ids) > 1):
            network.module.load_state_dict(pretrained_dict, strict = False)
        else:
            network.load_state_dict(pretrained_dict, strict = False) 

    def train_valid(self):
        device_ids = self.config['training']['gpus']
        if(len(device_ids) > 1):
            self.device = torch.device("cuda:0")
            self.net = nn.DataParallel(self.net, device_ids = device_ids)
        else:
            self.device = torch.device("cuda:{0:}".format(device_ids[0]))
        self.net.to(self.device)
        
        ckpt_dir    = self.config['training']['ckpt_dir']
        ckpt_prefix = self.config['training'].get('ckpt_prefix', None)
        if(ckpt_prefix is None):
            ckpt_prefix = directory_name(ckpt_dir)
        # iter_start  = self.config['training']['iter_start']       
        iter_start  = 0     
        iter_max    = self.config['training']['iter_max']
        iter_valid  = self.config['training']['iter_valid']
        iter_save   = self.config['training'].get('iter_save', None)
        early_stop_it = self.config['training'].get('early_stop_patience', None)
        if(iter_save is None):
            iter_save_list = [iter_max]
        elif(isinstance(iter_save, (tuple, list))):
            iter_save_list = iter_save
        else:
            iter_save_list = range(0, iter_max + 1, iter_save)

        self.max_val_dice = 0.0
        self.max_val_it   = 0
        self.best_model_wts = None 
        checkpoint = None
        # initialize the network with pre-trained weights
        ckpt_init_name = self.config['training'].get('ckpt_init_name', None)
        ckpt_init_mode = self.config['training'].get('ckpt_init_mode', 0)
        ckpt_for_optm  = None 
        if(ckpt_init_name is not None):
            checkpoint = torch.load(os.path.join(ckpt_dir, ckpt_init_name), map_location = self.device)
            pretrained_dict = checkpoint['model_state_dict']
            self.load_pretrained_weights(self.net, pretrained_dict, device_ids)

            if(ckpt_init_mode > 0): # Load  other information
                self.max_val_dice = checkpoint.get('valid_pred', 0)
                iter_start = checkpoint['iteration']
                self.max_val_it = iter_start
                self.best_model_wts = checkpoint['model_state_dict']
                ckpt_for_optm = checkpoint
        self.create_optimizer(self.get_parameters_to_update(), ckpt_for_optm)
        self.create_loss_calculator()
    
        self.trainIter  = iter(self.train_loader)
        
        logging.info("{0:} training start".format(str(datetime.now())[:-7]))
        self.summ_writer = SummaryWriter(self.config['training']['ckpt_dir'])
        self.glob_it = iter_start
        for it in range(iter_start, iter_max, iter_valid):
            lr_value = self.optimizer.param_groups[0]['lr']
            t0 = time.time()
            train_scalars = self.training()
            t1 = time.time()
            valid_scalars = self.validation()
            t2 = time.time()
            if(isinstance(self.scheduler, lr_scheduler.ReduceLROnPlateau)):
                self.scheduler.step(valid_scalars['avg_fg_dice'])
            else:
                self.scheduler.step()

            self.glob_it = it + iter_valid
            logging.info("\n{0:} it {1:}".format(str(datetime.now())[:-7], self.glob_it))
            logging.info('learning rate {0:}'.format(lr_value))
            logging.info("training/validation time: {0:.2f}s/{1:.2f}s".format(t1-t0, t2-t1))
            self.write_scalars(train_scalars, valid_scalars, lr_value, self.glob_it)

            if(valid_scalars is not None): 
                if(valid_scalars['avg_fg_dice'] > self.max_val_dice):
                    self.max_val_dice = valid_scalars['avg_fg_dice']
                    self.max_val_it   = self.glob_it
                    if(len(device_ids) > 1):
                        self.best_model_wts = copy.deepcopy(self.net.module.state_dict())
                    else:
                        self.best_model_wts = copy.deepcopy(self.net.state_dict())
                    save_dict = {'iteration': self.max_val_it,
                        'valid_pred': self.max_val_dice,
                        'model_state_dict': self.best_model_wts,
                        'optimizer_state_dict': self.optimizer.state_dict()}
                    save_name = os.path.join(ckpt_dir, "{}_best.pt".format(ckpt_prefix))
                    torch.save(save_dict, save_name) 
                    txt_file = open(os.path.join(ckpt_dir, "{}_best.txt".format(ckpt_prefix)), 'wt')
                    txt_file.write(str(self.max_val_it))
                    txt_file.close()
                else:
                    self.max_val_it   = self.glob_it

            stop_now = True if (early_stop_it is not None and \
                self.glob_it - self.max_val_it > early_stop_it) else False
            if ((self.glob_it in iter_save_list) or stop_now):
                save_dict = {'iteration': self.glob_it,
                             'model_state_dict': self.net.module.state_dict() \
                                 if len(device_ids) > 1 else self.net.state_dict(),
                             'optimizer_state_dict': self.optimizer.state_dict()}
                if(valid_scalars is not None):
                    save_dict['valid_pred']  = valid_scalars['avg_fg_dice']
                save_name = os.path.join(ckpt_dir, "{}_{}.pt".format(ckpt_prefix, self.glob_it))
                torch.save(save_dict, save_name) 
                txt_file = open(os.path.join(ckpt_dir, "{}_latest.txt".format(ckpt_prefix)), 'wt')
                txt_file.write(str(self.glob_it))
                txt_file.close()
            if(stop_now):
                logging.info("The training is early stopped")
                break
        # save the best performing checkpoint
        if(valid_scalars is not None):
            logging.info('The best performing iter is {0:}, valid dice {1:}'.format(\
                self.max_val_it, self.max_val_dice))
        self.summ_writer.close()
    
    def infer(self):
        device_ids = self.config['testing']['gpus']
        device = torch.device("cuda:{0:}".format(device_ids[0]))
        self.net.to(device)

        if(self.config['testing'].get('evaluation_mode', True)):
            self.net.eval()
            if(self.config['testing'].get('test_time_dropout', False)):
                def test_time_dropout(m):
                    if(type(m) == nn.Dropout):
                        logging.info('dropout layer')
                        m.train()
                self.net.apply(test_time_dropout)

        ckpt_mode = self.config['testing']['ckpt_mode']
        ckpt_name = self.get_checkpoint_name()
        if(ckpt_mode == 3):
            assert(isinstance(ckpt_name, (tuple, list)))
            self.infer_with_multiple_checkpoints()
            return 
        else:
            if(isinstance(ckpt_name, (tuple, list))):
                raise ValueError("ckpt_mode should be 3 if ckpt_name is a list")

        # load network parameters and set the network as evaluation mode
        print("ckpt name", ckpt_name)
        checkpoint = torch.load(ckpt_name, map_location = device, weights_only = False)
        self.net.load_state_dict(checkpoint['model_state_dict'])

        if(self.inferer is None):
            infer_cfg = self.config['testing']
            infer_cfg['class_num'] = self.config['network']['class_num']
            self.inferer = Inferer(infer_cfg)
        postpro_name = self.config['testing'].get('post_process', None)
        if(self.postprocessor is None and postpro_name is not None):
            self.postprocessor = self.postprocess_dict[postpro_name](self.config['testing'])
        infer_time_list = []
        with torch.no_grad():
            for data in self.test_loader:
                images = self.convert_tensor_type(data['image'])
                images = images.to(device)
    
                # for debug
                # for i in range(images.shape[0]):
                #     image_i = images[i][0]
                #     label_i = images[i][0]
                #     image_name = "temp/{0:}_image.nii.gz".format(names[0])
                #     label_name = "temp/{0:}_label.nii.gz".format(names[0])
                #     save_nd_array_as_image(image_i, image_name, reference_name = None)
                #     save_nd_array_as_image(label_i, label_name, reference_name = None)
                # continue
                start_time = time.time()
                
                pred = self.inferer.run(self.net, images)
                # convert tensor to numpy
                if(isinstance(pred, (tuple, list))):
                    pred = [item.cpu().numpy() for item in pred]
                else:
                    pred = pred.cpu().numpy()
                data['predict'] = pred
                # inverse transform
                for transform in self.test_transforms[::-1]:
                    if (transform.inverse):
                        data = transform.inverse_transform_for_prediction(data) 

                infer_time = time.time() - start_time
                infer_time_list.append(infer_time)
                self.save_outputs(data)
        infer_time_list = np.asarray(infer_time_list)
        time_avg, time_std = infer_time_list.mean(), infer_time_list.std()
        logging.info("testing time {0:} +/- {1:}".format(time_avg, time_std))

    def infer_with_multiple_checkpoints(self):
        """
        Inference with ensemble of multilple check points.
        """
        device_ids = self.config['testing']['gpus']
        device = torch.device("cuda:{0:}".format(device_ids[0]))

        if(self.inferer is None):
            infer_cfg  = self.config['testing']
            infer_cfg['class_num'] = self.config['network']['class_num']
            self.inferer = Inferer(infer_cfg)
        ckpt_names = self.config['testing']['ckpt_name']
        infer_time_list = []
        with torch.no_grad():
            for data in self.test_loader:
                images = self.convert_tensor_type(data['image'])
                images = images.to(device)
    
                # for debug
                # for i in range(images.shape[0]):
                #     image_i = images[i][0]
                #     label_i = images[i][0]
                #     image_name = "temp/{0:}_image.nii.gz".format(names[0])
                #     label_name = "temp/{0:}_label.nii.gz".format(names[0])
                #     save_nd_array_as_image(image_i, image_name, reference_name = None)
                #     save_nd_array_as_image(label_i, label_name, reference_name = None)
                # continue
                start_time = time.time()
                predict_list = []
                for ckpt_name in ckpt_names:
                    checkpoint = torch.load(ckpt_name, map_location = device)
                    self.net.load_state_dict(checkpoint['model_state_dict'])
                    
                    pred = self.inferer.run(self.net, images)
                    # convert tensor to numpy
                    if(isinstance(pred, (tuple, list))):
                        pred = [item.cpu().numpy() for item in pred]
                    else:
                        pred = pred.cpu().numpy()
                    predict_list.append(pred)
                pred = np.mean(predict_list, axis=0)
                data['predict'] = pred
                # inverse transform
                for transform in self.test_transforms[::-1]:
                    if (transform.inverse):
                        data = transform.inverse_transform_for_prediction(data) 
                
                infer_time = time.time() - start_time
                infer_time_list.append(infer_time)
                self.save_outputs(data)
        infer_time_list = np.asarray(infer_time_list)
        time_avg, time_std = infer_time_list.mean(), infer_time_list.std()
        logging.info("testing time {0:} +/- {1:}".format(time_avg, time_std))

    def save_outputs(self, data):
        """
        Save prediction output. 

        :param data: (dictionary) A data dictionary with prediciton result and other 
            information such as input image name. 
        """
        output_dir = self.config['testing']['output_dir']
        ignore_dir = self.config['testing'].get('filename_ignore_dir', True)
        save_prob  = self.config['testing'].get('save_probability', False)
        label_source = self.config['testing'].get('label_source', None)
        label_target = self.config['testing'].get('label_target', None)
        filename_replace_source = self.config['testing'].get('filename_replace_source', None)
        filename_replace_target = self.config['testing'].get('filename_replace_target', None)
        if(not os.path.exists(output_dir)):
            os.makedirs(output_dir, exist_ok=True)

        names, pred = data['names'], data['predict']
        if(isinstance(pred, (list, tuple))):
            pred =  pred[0]
        prob   = scipy.special.softmax(pred, axis = 1) 
        output = np.asarray(np.argmax(prob,  axis = 1), np.uint8)
        if((label_source is not None) and (label_target is not None)):
            output = convert_label(output, label_source, label_target)
        if(self.postprocessor is not None):
            for i in range(output.shape[0]):
                output[i] = self.postprocessor(output[i])
        # save the output and (optionally) probability predictions
        test_dir = self.config['dataset'].get('test_dir', None)
        if(test_dir is None):
            test_dir = self.config['dataset']['train_dir']

        for i in range(output.shape[0]):
            save_name = portable_basename(names[i][0]) if ignore_dir else flatten_path(names[i][0])
            if((filename_replace_source is  not None) and (filename_replace_target is not None)):
                save_name = save_name.replace(filename_replace_source, filename_replace_target)
            print(save_name)
            save_name = os.path.join(output_dir, save_name)
            reference_name = manifest_path(test_dir, names[i][0])
            save_nd_array_as_image(output[i], save_name, reference_name)
            if(not save_prob):
                continue
            save_prefix, save_extension = split_image_extension(save_name)
            
            class_num = prob.shape[1]
            for c in range(0, class_num):
                temp_prob = prob[i][c]
                prob_save_name = "{}_prob_{}{}".format(save_prefix, c, save_extension)
                if(len(temp_prob.shape) == 2):
                    temp_prob = np.asarray(temp_prob * 255, np.uint8)
                save_nd_array_as_image(temp_prob, prob_save_name, reference_name)
