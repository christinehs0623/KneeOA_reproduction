"""DenseNet-161 regional correlations using models/densenet.ckpt."""
from regional_correlation.cli import main


if __name__ == '__main__':
    main(default_model='densenet')
