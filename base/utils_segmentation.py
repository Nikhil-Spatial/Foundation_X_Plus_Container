import torch
import numpy as np


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()

        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        #print(target, pred, batch_size, correct, res)
        return res

def save_model(model, optimizer, log_writter_SEGMENTATION, epoch, save_file, model_ema=None):
    print('==> Saving...',file=log_writter_SEGMENTATION)
    if model_ema is not None:
        state = {
            'model': model.state_dict(),
            'teacher_model': model_ema.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
        }
    else:
        state = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
        }
    torch.save(state, save_file)
    del state

def save_model2(model, optimizerA, optimizerB,  log_writter_SEGMENTATION, epoch, save_file, model_ema=None):
    # optimizerA == ADAMW
    # optimizerB == SGD
    print('==> Saving...',file=log_writter_SEGMENTATION)
    if model_ema is not None:
        state = {
            'model': model.state_dict(),
            'teacher_model': model_ema.state_dict(),
            'optimizer_adamw': optimizerA.state_dict(),
            'optimizer_sgd': optimizerB.state_dict(),
            'epoch': epoch,
        }
    else:
        state = {
            'model': model.state_dict(),
            'optimizer_adamw': optimizerA.state_dict(),
            'optimizer_sgd': optimizerB.state_dict(),
            'epoch': epoch,
        }
    torch.save(state, save_file)
    del state


def dice_score(im1, im2, empty_score=1.0):
    im1 = np.asarray(im1 > 0.5).astype(bool)
    im2 = np.asarray(im2 > 0.5).astype(bool)

    if im1.shape != im2.shape:
        raise ValueError("Shape mismatch: im1 and im2 must have the same shape.")

    im_sum = im1.sum() + im2.sum()
    if im_sum == 0:
        return empty_score

    intersection = np.logical_and(im1, im2)

    return 2. * intersection.sum() / im_sum


def mean_dice_coef(y_true,y_pred):
    sum=0
    for i in range (y_true.shape[0]):
        sum += dice_score(y_true[i,:,:,:],y_pred[i,:,:,:])
    return sum/y_true.shape[0]

def torch_dice_coef_loss(y_true,y_pred, smooth=1.):
    y_true_f = torch.flatten(y_true)
    y_pred_f = torch.flatten(y_pred)
    intersection = torch.sum(y_true_f * y_pred_f)
    return 1. - ((2. * intersection + smooth) / (torch.sum(y_true_f) + torch.sum(y_pred_f) + smooth))


def step_decay(step, start_lr, total_epoch, step_inc=20):

    lr = start_lr
    progress = (step - step_inc) / float(total_epoch - step_inc)
    progress = np.clip(progress, 0.0, 1.0)
    lr = lr * 0.5 * (1. + np.cos(np.pi * progress))

    lr = lr * np.minimum(1., step / step_inc)

    return lr

