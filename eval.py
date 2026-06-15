import os

import train
from logger import create_logger


if __name__ == "__main__":
    _, config = train.parse_option()
    config.defrost()
    config.EVAL_MODE = True
    config.freeze()

    os.makedirs(config.OUTPUT, exist_ok=True)
    train.logger = create_logger(output_dir=config.OUTPUT, name=f"{config.MODEL.NAME}")
    train.main(config)
