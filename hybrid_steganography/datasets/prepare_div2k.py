from pathlib import Path
import random
import shutil

from PIL import Image, ImageOps


# ============================================================
# PROJECT PATHS
# ============================================================

# hybrid_steganography/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# DL/dataset/
DATASET_ROOT = PROJECT_ROOT.parent / "dataset" / "DIV2K"

# Original DIV2K datasets
TRAIN_SOURCE = DATASET_ROOT / "DIV2K_train_HR"
VALIDATION_SOURCE = DATASET_ROOT / "DIV2K_valid_HR"

# Processed dataset will be created inside hybrid_steganography/data/
OUTPUT_ROOT = PROJECT_ROOT / "data"
PREPARED_MARKER = OUTPUT_ROOT / ".prepared"

TRAIN_DIR = OUTPUT_ROOT / "train"
TEST_DIR = OUTPUT_ROOT / "test"
VALIDATION_DIR = OUTPUT_ROOT / "validation"


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42 #standard seed for reproducibility 

TRAIN_COUNT = 700 
TEST_COUNT = 100

IMAGE_EXTENSIONS = { # Supported image extensions
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def get_images(directory):
    """
    Get all supported image files from a directory.
    """

    if not directory.exists():
        raise FileNotFoundError(
            f"\nDataset directory not found:\n{directory.resolve()}"
        )

    images = [
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    return sorted(images)


def create_directories():
    """
    Create processed dataset directories.
    """

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)


def clear_directory(directory):
    """
    Delete previously generated files so that
    running the script again does not create duplicates.
    """

    if not directory.exists():
        return

    for item in directory.iterdir():

        if item.is_file() or item.is_symlink():
            item.unlink()

        elif item.is_dir():
            shutil.rmtree(item)


# ============================================================
# AUGMENTATION
# ============================================================

def augment_image(image):
    """
    Generate one augmented version of the image.

    Only spatial augmentation is used.

    Possible transformations:
        - Horizontal flip
        - Vertical flip
        - 90 degree rotation
        - 180 degree rotation
        - 270 degree rotation
    """

    choice = random.choice(
        [
            "horizontal_flip",
            "vertical_flip",
            "rotation",
        ]
    )

    if choice == "horizontal_flip":
        return ImageOps.mirror(image)

    elif choice == "vertical_flip":
        return ImageOps.flip(image)

    elif choice == "rotation":
        angle = random.choice([90, 180, 270])
        return image.rotate(angle, expand=False)

    return image


# ============================================================
# TRAINING DATA
# ============================================================

def prepare_training(train_files):
    """
    Create the training dataset.

    700 original images
        +
    700 augmented images
        =
    1400 training images
    """

    print("\nPreparing TRAINING dataset...")

    for index, source_path in enumerate(train_files):

        image = Image.open(source_path).convert("RGB")

        # ----------------------------------------------------
        # Original image
        # ----------------------------------------------------

        original_path = TRAIN_DIR / f"{index + 1:04d}.png"

        image.save(original_path)

        # ----------------------------------------------------
        # Augmented image
        # ----------------------------------------------------

        augmented_image = augment_image(image)

        augmented_path = (
            TRAIN_DIR / f"{index + 1:04d}_aug.png"
        )

        augmented_image.save(augmented_path)

    total = len(list(TRAIN_DIR.glob("*.png")))

    print(f"Original training images : {len(train_files)}")
    print(f"Augmented training images: {len(train_files)}")
    print(f"Total training images    : {total}")


# ============================================================
# TEST DATA
# ============================================================

def prepare_test(test_files):
    """
    Create the test dataset.

    IMPORTANT:
    No augmentation is applied to test images.
    """

    print("\nPreparing TEST dataset...")

    for index, source_path in enumerate(test_files):

        image = Image.open(source_path).convert("RGB")

        output_path = TEST_DIR / f"{index + 1:04d}.png"

        image.save(output_path)

    total = len(list(TEST_DIR.glob("*.png")))

    print(f"Test images: {total}")


# ============================================================
# VALIDATION DATA
# ============================================================

def prepare_validation(validation_files):
    """
    Create the validation dataset.

    IMPORTANT:
    No augmentation is applied to validation images.
    """

    print("\nPreparing VALIDATION dataset...")

    for index, source_path in enumerate(validation_files):

        image = Image.open(source_path).convert("RGB")

        output_path = (
            VALIDATION_DIR / f"{index + 1:04d}.png"
        )

        image.save(output_path)

    total = len(
        list(VALIDATION_DIR.glob("*.png"))
    )

    print(f"Validation images: {total}")


def prepare_secrets(train_secret_files, validation_secret_files):
    """Create independent secret pools without modifying DIV2K originals."""
    secret_train_dir = OUTPUT_ROOT / "secret" / "train"
    secret_validation_dir = OUTPUT_ROOT / "secret" / "validation"
    clear_directory(secret_train_dir)
    clear_directory(secret_validation_dir)
    secret_train_dir.mkdir(parents=True, exist_ok=True)
    secret_validation_dir.mkdir(parents=True, exist_ok=True)

    for index, source_path in enumerate(train_secret_files, start=1):
        Image.open(source_path).convert("RGB").save(
            secret_train_dir / f"secret_{index:04d}.png"
        )
    for index, source_path in enumerate(validation_secret_files, start=1):
        Image.open(source_path).convert("RGB").save(
            secret_validation_dir / f"secret_{index:04d}.png"
        )
    print(f"Training secret images  : {len(train_secret_files)}")
    print(f"Validation secret images: {len(validation_secret_files)}")


# ============================================================
# DATASET SPLIT
# ============================================================

def create_train_test_split(all_train_files):
    """
    Split the 800 DIV2K training images into:

        700 → training
        100 → test

    The split is deterministic because SEED is fixed.
    """

    files = all_train_files.copy()

    random.seed(SEED)

    random.shuffle(files)

    train_files = files[:TRAIN_COUNT]

    test_files = files[
        TRAIN_COUNT:
        TRAIN_COUNT + TEST_COUNT
    ]

    return train_files, test_files


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("DIV2K DATASET PREPARATION")
    print("=" * 60)

    print("\nProject root:")
    print(PROJECT_ROOT.resolve())

    print("\nDataset root:")
    print(DATASET_ROOT.resolve())

    print("\nTraining source:")
    print(TRAIN_SOURCE.resolve())

    print("\nValidation source:")
    print(VALIDATION_SOURCE.resolve())

    # --------------------------------------------------------
    # Check dataset directories
    # --------------------------------------------------------

    if not TRAIN_SOURCE.exists():

        raise FileNotFoundError(
            f"\nTraining dataset not found:\n"
            f"{TRAIN_SOURCE.resolve()}"
        )

    if not VALIDATION_SOURCE.exists():

        raise FileNotFoundError(
            f"\nValidation dataset not found:\n"
            f"{VALIDATION_SOURCE.resolve()}"
        )

    # --------------------------------------------------------
    # Read original datasets
    # --------------------------------------------------------

    all_train_files = get_images(TRAIN_SOURCE)

    validation_files = get_images(
        VALIDATION_SOURCE
    )

    print("\n" + "-" * 60)

    print(
        f"DIV2K training images found : "
        f"{len(all_train_files)}"
    )

    print(
        f"DIV2K validation images found: "
        f"{len(validation_files)}"
    )

    print("-" * 60)

    # --------------------------------------------------------
    # Verify expected dataset size
    # --------------------------------------------------------

    if len(all_train_files) != 800:

        raise ValueError(
            f"\nExpected exactly 800 DIV2K training images "
            f"but found {len(all_train_files)}."
        )

    if len(validation_files) != 100:

        raise ValueError(
            f"\nExpected exactly 100 DIV2K validation images "
            f"but found {len(validation_files)}."
        )

    if PREPARED_MARKER.exists():
        print("\nProcessed dataset already exists; skipping preparation and augmentation.")
        print(f"Processed dataset location: {OUTPUT_ROOT.resolve()}")
        return

    processed_counts = (
        len(get_images(TRAIN_DIR)) if TRAIN_DIR.exists() else 0,
        len(get_images(TEST_DIR)) if TEST_DIR.exists() else 0,
        len(get_images(VALIDATION_DIR)) if VALIDATION_DIR.exists() else 0,
    )
    secret_train_dir = OUTPUT_ROOT / "secret" / "train"
    secret_validation_dir = OUTPUT_ROOT / "secret" / "validation"
    secret_counts = (
        len(get_images(secret_train_dir)) if secret_train_dir.exists() else 0,
        len(get_images(secret_validation_dir)) if secret_validation_dir.exists() else 0,
    )
    if processed_counts == (1400, 100, 100) and secret_counts == (100, 100):
        PREPARED_MARKER.touch()
        print("\nComplete processed dataset found; skipping preparation and augmentation.")
        print(f"Processed dataset location: {OUTPUT_ROOT.resolve()}")
        return

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    create_directories()

    # --------------------------------------------------------
    # Clear previous generated dataset
    # --------------------------------------------------------

    print("\nClearing previous processed dataset...")

    clear_directory(TRAIN_DIR)
    clear_directory(TEST_DIR)
    clear_directory(VALIDATION_DIR)

    # Recreate directories after clearing
    create_directories()

    # --------------------------------------------------------
    # Create 700 / 100 split
    # --------------------------------------------------------

    print("\nCreating 700 / 100 train-test split...")

    train_files, test_files = create_train_test_split(
        all_train_files
    )

    print(f"Training split: {len(train_files)}")
    print(f"Test split    : {len(test_files)}")

    # --------------------------------------------------------
    # Prepare datasets
    # --------------------------------------------------------

    prepare_training(train_files)

    prepare_test(test_files)

    prepare_validation(validation_files)

    # The held-out training images are disjoint from the 700 cover images.
    prepare_secrets(all_train_files[TRAIN_COUNT:], validation_files)

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    train_total = len(
        list(TRAIN_DIR.glob("*.png"))
    )

    test_total = len(
        list(TEST_DIR.glob("*.png"))
    )

    validation_total = len(
        list(VALIDATION_DIR.glob("*.png"))
    )

    print("\n")
    print("=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)

    print(f"\nTrain      : {train_total}")
    print(f"Validation : {validation_total}")
    print(f"Test       : {test_total}")

    print("\nExpected:")
    print("Train      : 1400")
    print("Validation : 100")
    print("Test       : 100")

    print("\nProcessed dataset location:")
    print(OUTPUT_ROOT.resolve())

    print("\nOriginal datasets were NOT modified.")

    PREPARED_MARKER.touch()

    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()