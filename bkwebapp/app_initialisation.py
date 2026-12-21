# app_initialisation.py
import configparser
import os

from bkanalysis.config import config_helper as ch
from bkanalysis.managers import DataManager, MarketManager, TransformationManager, FigureManager


def read_config():
    """The config.ini; config_source() honours BK_DATA_ROOT (config/config.ini under the data root), like the pipeline."""
    config = configparser.ConfigParser()
    source = ch.config_source()
    if len(config.read(source)) != 1:
        raise OSError(f"no config found in {os.path.abspath(source)}")
    return config


def get_data_path():
    """The folder of the data files (DATA_PATH, default /data): the pipeline's output folder."""
    return os.getenv("DATA_PATH", "/data")


def initialize_managers(ref_currency: str, config=None):
    """initialise the managers, from `config` or else the config.ini read here"""
    if config is None:
        config = read_config()

    data_path = get_data_path()

    data_manager = DataManager(config)
    print(f"Reading Data from {os.path.abspath(data_path)}.")
    data_manager.load_pregenerated_data(os.path.join(data_path, "data_manager.csv"))

    market_manager = MarketManager(ref_currency)
    market_manager.load_pregenerated_data(os.path.join(data_path, "data_market.csv"))

    transformation_manager = TransformationManager(data_manager, market_manager)

    figure_manager = FigureManager(transformation_manager)

    return data_manager, market_manager, transformation_manager, figure_manager
