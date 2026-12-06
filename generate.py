import sys
import os.path

import yaml
import logging
import argparse
from pathlib import Path
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch.autograd
from tqdm import tqdm
from scour import scour

from inkler.inkler import Inkler
from inkler.book_entry import BookDataset
from inkler.stroke_topology import get_stroke_topology

import matplotlib.pyplot as plt
import matplotlib as mpl

# uses the same hash seed each time, rather than generating IDs based on a random or varying seed.
mpl.rcParams["svg.hashsalt"] = "fixed"

# Simplify plotted paths where possible.
mpl.rcParams["path.simplify"] = True
# 1 max simplification
mpl.rcParams["path.simplify_threshold"] = 1.

scour_options = scour.sanitizeOptions({
    "digits": 3,                 # SVG coordinate precision
    "cdigits": 3,                # Cubic Bézier coordinate precision
    "remove_metadata": True,     # Remove unnecessary metadata
    "remove_descriptive_elements": True,
    "strip_comments": True,      # Remove XML comments
    "shorten_ids": True,         # Shorten SVG element IDs
    "indent_type": "none",       # Remove indentation
    "newlines": False,           # Remove line breaks
})


logger = logging.getLogger(__name__)
DATASETS = ["train_data", "val_data", "test_data"]
LEVEL_NAMES = {
    -1: "sentence",
    0: "paragraph",
    1: "chapter",
    2: "book"
}

def parse_args(args):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--yaml_path",
        required=True,
        type=str,
        help="Path to training yaml file"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--n_points",
        type=int,
        default=64,
        help="Number of points per stroke"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Path to output directory"
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help="Number of processes to run in parallel"
    )
    return parser.parse_args(args)


def _save_svg_worker(coords_np, out_path):
    """
    Worker function executed in a separate process.
    Uses pure Object-Oriented Matplotlib without pyplot overhead.
    """
    fig = plt.Figure(figsize=(2, 2), frameon=False)
    # add_axes([0, 0, 1, 1]) fills the entire canvas, eliminating the need for tight_layout()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.plot(*coords_np, color="black")

    # Generate SVG in memory instead of saving to disk.
    from io import StringIO

    svg_buffer = StringIO()
    fig.savefig(
        svg_buffer,
        format="svg",
        transparent=True,
        metadata={"Date": None}
    )

    # Apply Scour optimization directly to the SVG string.
    optimized_svg = scour.scourString(
        svg_buffer.getvalue(),
        scour_options
    )

    # Write the optimized SVG.
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(optimized_svg)

    # fig.savefig(out_path, format="svg", transparent=True, metadata={"Date": None})
    fig.clear()


def main(args):
    cnsl = logging.StreamHandler()
    logging.basicConfig(
        level=logging.INFO,  #todo flag
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%y-%m-%d %H:%M",
        handlers=[cnsl]
    )

    model_path = args.model_path
    train_path = args.yaml_path
    out_dir = args.out_dir
    n_points = args.n_points
    n_jobs = args.n_jobs
    with ProcessPoolExecutor(max_workers=n_jobs) as executor, torch.no_grad():

        if not os.path.isfile(train_path):
            raise FileNotFoundError("Training yaml file not found")

        with open(train_path, "r") as yaml_file:
            train_dict = yaml.load(yaml_file, Loader=yaml.FullLoader)

        model = Inkler.load_from_checkpoint(
            model_path,
            lr=train_dict["train"]["lr"],
            optim_params=train_dict["train"].get("optim_params", None),
            scheduler_params=train_dict["train"].get("scheduler_params", None),
            warmup_params=train_dict["train"].get("warmup_params", None),
            **train_dict["model"]
        ).eval()
        logger.info(f"Loaded Inkler from checkpoint at path {model_path}")

        Path(out_dir).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(train_path, os.path.join(out_dir, "config.yaml"))
        out_dir = os.path.join(out_dir, "glyphs")
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        # Cache set to avoid redundant OS mkdir system calls
        created_dirs = set()
        for dataset in DATASETS:
            logger.info(f"Loading book dataset type {dataset}...")
            train_dict[dataset]["batch_size"] = 1
            dataloader = BookDataset(
                seq_len=int(train_dict["model"]["seq_len"]),
                in_dim=int(train_dict["model"]["d_model"]),
                **train_dict[dataset]
            )
            logger.info(f"Loaded book set with {dataloader.n_books} entries")
            logger.info("Start generating glyphs...")
            for batch in tqdm(dataloader):
                result_dict = model.forward(
                    x_sentence=batch["texts"],
                    hierarchy=batch["hierarchy"],
                    attention_mask=batch["masks"]
                )
                glyph_futures = []
                val_glyphs = {key: val for key, val in result_dict.items() if "glyph" in key}
                for glyph_level, glyph in val_glyphs.items():
                    try:
                        level = int(glyph_level.replace("glyph_", ""))
                    except:
                        break
                    topology = get_stroke_topology(
                        n_strokes=model.n_strokes if model.consistent_hierarchy else model.n_strokes * 2 ** (level + 2),
                        n_connect=model.n_connect,
                        use_connector_stroke=True,
                    )
                    pg = model.character(glyph, topology=topology, n_points=n_points)
                    deplex_mask = result_dict.get(glyph_level.replace("glyph_", "deplex_mask_"))

                    for i_gfd, glyph_for_drawing in enumerate(pg.transpose(0, 1)):
                        if deplex_mask is not None and not (~deplex_mask.bool())[0, i_gfd]:
                            logger.info(f"Finished drawing level {LEVEL_NAMES[level]}")
                            break
                        for i_glyph, rg in enumerate(glyph_for_drawing):
                            glyph_out =  f"{"_".join(batch["titles"][i_glyph].split(" "))}_BY_{
                                "_".join(batch["authors"][i_glyph].split(" "))}"

                            sub_dir = os.path.join(out_dir, glyph_out)
                            if sub_dir not in created_dirs:
                                Path(sub_dir).mkdir(parents=True, exist_ok=True)
                                created_dirs.add(sub_dir)

                            save_name = f"level_{LEVEL_NAMES[level]}_{i_gfd}.svg"
                            save_path = os.path.join(sub_dir, save_name)
                            if os.path.exists(save_path):
                                continue
                            lines = rg[~(rg[:, 1:].flatten(1) == rg[:, :-1].flatten(1)).all(-1)].permute(2, 1, 0).detach().cpu().numpy()
                            glyph_futures.append(executor.submit(_save_svg_worker, lines, save_path))

                        # clear
                        del glyph_for_drawing
                # Wait for all pending SVG writes to finish for this dataset
                for gf in as_completed(glyph_futures):
                    gf.result()

                plt.close("all")



if __name__ == "__main__":
    main(parse_args(sys.argv[1:]))