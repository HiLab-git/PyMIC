# -*- coding: utf-8 -*-
from __future__ import print_function, division
import logging
import os
from pymic.util.path_utils import portable_basename, manifest_path, split_image_extension
import numpy as np
import random
import time
import torch
import scipy
from pymic.io.image_read_write import save_nd_array_as_image
from pymic.loss.seg.dice import DiceLoss
from pymic.loss.seg.ce   import CrossEntropyLoss
from pymic.net_run.weak_sup import WSLDMPLS
from pymic.util.ramps import get_rampup_ratio

class WSLDMSPS(WSLDMPLS):
    """
    Weakly supervised segmentation based on Dynamically Mixed Pseudo Labels Supervision.

    * Reference: Meng Han, Xiangde Luo, Xiangjiang Xie, Wenjun Liao, Shichuan Zhang, Tao Song,
      Guotai Wang, Shaoting Zhang. DMSPS: Dynamically mixed soft pseudo-label supervision for 
      scribble-supervised medical image segmentation.
      `Medical Image Analysis 2024. <https://www.sciencedirect.com/science/article/pii/S1361841524001993>`_ 
    
    :param config: (dict) A dictionary containing the configuration.
    :param stage: (str) One of the stage in `train` (default), `inference` or `test`. 

    .. note::

        In the configuration dictionary, in addition to the four sections (`dataset`,
        `network`, `training` and `inference`) used in fully supervised learning, an 
        extra section `weakly_supervised_learning` is needed. See :doc:`usage.wsl` for details.
    """
    def __init__(self, config, stage = 'train'):
        super(WSLDMSPS, self).__init__(config, stage)
  
    def training(self):
        class_num   = self.config['network']['class_num']
        iter_valid  = self.config['training']['iter_valid']
        wsl_cfg     = self.config['weakly_supervised_learning']
        iter_max     = self.config['training']['iter_max']
        rampup_start = wsl_cfg.get('rampup_start', 0)
        rampup_end   = wsl_cfg.get('rampup_end', iter_max)
        pseudo_loss_type = wsl_cfg.get('pseudo_sup_loss', 'ce_loss')
        if (pseudo_loss_type not in ('dice_loss', 'ce_loss')):
            raise ValueError("""For pseudo supervision loss, only dice_loss and ce_loss \
                are supported.""")
        pseudo_loss_func = CrossEntropyLoss() if pseudo_loss_type == 'ce_loss' else DiceLoss()
        train_loss, train_loss_sup, train_loss_reg = 0, 0, 0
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
            # get the inputs
            inputs = self.convert_tensor_type(data['image'])
            y      = self.convert_tensor_type(data['label_prob'])  
                         
            inputs, y = inputs.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            # zero the parameter gradients
            self.optimizer.zero_grad()
                
            # forward + backward + optimize
            outputs1, outputs2 = self.net(inputs)
            t2 = time.time()

            loss_sup1 = self.get_loss_value(data, outputs1, y) 
            loss_sup2 = self.get_loss_value(data, outputs2, y) 
            loss_sup  = 0.5 * (loss_sup1 + loss_sup2)

            # get pseudo label with dynamic mixture
            outputs_soft1 = torch.softmax(outputs1, dim=1)
            outputs_soft2 = torch.softmax(outputs2, dim=1)
            alpha = random.random() 
            soft_pseudo_label = alpha * outputs_soft1.detach() + (1.0-alpha) * outputs_soft2.detach()
            
            loss_dict1 = {"prediction":outputs_soft1, 'ground_truth':soft_pseudo_label}
            loss_dict2 = {"prediction":outputs_soft2, 'ground_truth':soft_pseudo_label}
            loss_reg   = 0.5 * (pseudo_loss_func(loss_dict1) + pseudo_loss_func(loss_dict2))

            rampup_ratio = get_rampup_ratio(self.glob_it, rampup_start, rampup_end, "sigmoid")
            regular_w    = wsl_cfg.get('regularize_w', 8.0) * rampup_ratio
            loss         = loss_sup + regular_w*loss_reg
            t3 = time.time()
            loss.backward()
            t4 = time.time()
            self.optimizer.step()
 
            train_loss = train_loss + loss.item()
            train_loss_sup = train_loss_sup + loss_sup.item()
            train_loss_reg = train_loss_reg + loss_reg.item() 
            
            data_time = data_time + t1 - t0 
            gpu_time  = gpu_time  + t2 - t1
            loss_time = loss_time + t3 - t2
            back_time = back_time + t4 - t3
        train_avg_loss = train_loss / iter_valid
        train_avg_loss_sup = train_loss_sup / iter_valid
        train_avg_loss_reg = train_loss_reg / iter_valid

        train_scalers = {'loss': train_avg_loss, 'loss_sup':train_avg_loss_sup,
            'loss_reg': train_avg_loss_reg, 'regular_w':regular_w,
            'data_time': data_time, 'forward_time':gpu_time, 
            'loss_time':loss_time, 'backward_time':back_time}
        return train_scalers
    
    def save_outputs(self, data):
        """
        Save prediction output. 

        :param data: (dictionary) A data dictionary with prediciton result and other 
            information such as input image name. 
        """
        output_dir = self.config['testing']['output_dir']
        test_mode  = self.config['testing'].get('dmsps_test_mode', 0)
        uct_threshold = self.config['testing'].get('dmsps_uncertainty_threshold', 0.1)
        # DMSPS_test_mode == 0: only save the segmentation label for the main decoder
        # DMSPS_test_mode == 1: save all the results, including the the probability map of each decoder,
        # the uncertainty map, and the confident predictions
        if(not os.path.exists(output_dir)):
            os.makedirs(output_dir, exist_ok=True)

        names, pred  = data['names'], data['predict']
        pred0, pred1 = pred
        prob0   = scipy.special.softmax(pred0, axis = 1) 
        prob1   = scipy.special.softmax(pred1, axis = 1) 
        prob_mean = (prob0 + prob1) / 2
        lab0     = np.asarray(np.argmax(prob0,  axis = 1), np.uint8)
        lab1     = np.asarray(np.argmax(prob1,  axis = 1), np.uint8)
        lab_mean = np.asarray(np.argmax(prob_mean,  axis = 1), np.uint8)

        # save the output and (optionally) probability predictions
        test_dir = self.config['dataset'].get('test_dir', None)
        if(test_dir is None):
            test_dir = self.config['dataset']['train_dir']
        img_name  = portable_basename(names[0][0])
        print(img_name)
        lab0_name = img_name
        if lab0_name.endswith(".h5"):
            lab0_name = lab0_name[:-3] + ".nii.gz"
        lab_stem, lab_extension = split_image_extension(lab0_name)
        save_nd_array_as_image(lab0[0], os.path.join(output_dir, lab0_name), manifest_path(test_dir, names[0][0]))
        if(test_mode == 1):
            lab1_name = lab_stem + "_predaux" + lab_extension
            save_nd_array_as_image(lab1[0], os.path.join(output_dir, lab1_name), manifest_path(test_dir, names[0][0]))
            C = pred0.shape[1]
            uct = -1.0 * np.sum(prob_mean * np.log(prob_mean), axis=1, keepdims=False)/ np.log(C)
            uct_name = lab_stem + "_uncertainty" + lab_extension
            save_nd_array_as_image(uct[0], os.path.join(output_dir, uct_name), manifest_path(test_dir, names[0][0]))
            conf_mask = uct < uct_threshold
            conf_lab  = conf_mask * lab_mean + (1 - conf_mask)*4
            conf_lab_name = lab_stem + "_seeds_expand" + lab_extension
            
            # get the largest connected component in each slice for each class
            D, H, W = conf_lab[0].shape
            from pymic.util.image_process import get_largest_k_components
            for d in range(D):
                lab2d = conf_lab[0][d]
                for c in range(C):
                    lab2d_c = lab2d == c 
                    mask_c  = get_largest_k_components(lab2d_c, k = 1)
                    diff = lab2d_c != mask_c
                    if(np.sum(diff) > 0):
                        lab2d[diff] = C 
                conf_lab[0][d] = lab2d
            save_nd_array_as_image(conf_lab[0], os.path.join(output_dir, conf_lab_name), manifest_path(test_dir, names[0][0]))
