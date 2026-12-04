import warnings
warnings.filterwarnings('ignore')
from ultralytics.nn.tasks import RTDETRDetectionModel

if __name__ == '__main__':
    # The exact model used in the paper (FMD-RTDETR).
    cfg = 'ultralytics/cfg/models/rt-detr/FMD-RTDETR.yaml'

    # The FSBEC dataset has 4 classes. The YAML ships with nc=80 (the generic
    # default), so nc=4 must be passed explicitly here; otherwise the parameter
    # count and GFLOPs would correspond to an 80-class detector.
    model = RTDETRDetectionModel(cfg, nc=4, verbose=False)
    model.eval()

    # Training-time (multi-branch) model information.
    print('training-time model:')
    model.info()

    # Fuse the structurally re-parameterizable branches into equivalent single
    # convolutions, giving the deployment model reported in the paper.
    print('after fuse (deployment model):')
    model.fuse()
