"""The Swipe-1 splits (model.ipynb, cell 2), from the Hugging Face cache once downloaded."""
SPLITS = ("train", "val", "test")


def load_splits(config=None, names=SPLITS):
    """{"train", "val", "test"} -> Hugging Face Dataset, as config["paths"]["dataset"] names them."""
    from datasets import load_dataset

    if config is None:
        from ..config import load_config

        config = load_config()

    dataset = config["paths"]["dataset"]
    splits = load_dataset(dataset["name"], dataset["subset"])

    return {name: splits[dataset["split_names"][name]] for name in names}
