import sys
import os
import random
import matplotlib.pyplot as plt
from PIL import ImageOps

DEFAULT_OUTPUT_DIR = "augmented_directory"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def mirror(image):
    return ImageOps.mirror(image)


def flip(image):
    return ImageOps.flip(image)


def posterize(image):
    rgb_image = image.convert("RGB")
    return ImageOps.posterize(rgb_image, 2)


def contrast(image):
    return ImageOps.autocontrast(image, cutoff=2)


def rotation(image):
    return image.rotate(45, expand=True)


def projective(image):
    width, height = image.size
    coeffs = [1, 0.4, -width * 0.2, 0, 1, 0]
    return image.transform(
        (width, height),
        ImageOps.Image.AFFINE,
        coeffs,
        ImageOps.Image.BICUBIC)


TRANSFORMS = {
    "Mirror": mirror,
    "Flip": flip,
    "Posterize": posterize,
    "Contrast": contrast,
    "Rotation": rotation,
    "Projective": projective
}


def display(transformations):
    n_cols = len(transformations)
    fig, axes = plt.subplots(1, n_cols, figsize=(n_cols * 3, 3))

    for col, (title, img) in enumerate(transformations.items()):
        axes[col].imshow(img)
        axes[col].set_title(title, fontsize=10)
        axes[col].axis('off')

    plt.tight_layout()
    plt.show()


def process_single_image(image_path, output_dir):
    name = os.path.basename(image_path)
    name_without_ext, ext = os.path.splitext(name)
    os.makedirs(output_dir, exist_ok=True)

    try:
        with ImageOps.Image.open(image_path) as original:
            results = {"Original": original.copy()}
            for suffix, func in TRANSFORMS.items():
                results[suffix] = func(original)

            for suffix, img in results.items():
                new_name = f"{name_without_ext}_{suffix}{ext}"
                img.save(os.path.join(output_dir, new_name))

            display(results)
    except Exception as e:
        print(f"Erreur lors du traitement de {image_path} : {e}")


def collect_images_by_dir(base_dir):
    """Recense les chemins d'images groupés par sous-dossier."""
    dir_images = {}
    for root, _, files in os.walk(base_dir):
        imgs = [
            os.path.join(root, f) for f in files
            if os.path.splitext(f)[1] in IMAGE_EXTENSIONS
        ]
        if imgs:
            dir_images[root] = imgs
    return dir_images


def balance_folder(src_dir, images, target_count, base_dir, output_base):
    """Sauvegarde les originales et génère le manque jusqu'à target_count."""
    rel_path = os.path.relpath(src_dir, base_dir)
    output_dir = os.path.join(output_base, rel_path)
    os.makedirs(output_dir, exist_ok=True)

    for img_path in images:
        name, ext = os.path.splitext(os.path.basename(img_path))
        with ImageOps.Image.open(img_path) as img:
            img.save(os.path.join(output_dir, f"{name}_Original{ext}"))

    needed = target_count - len(images)
    for i in range(needed):
        img_path = images[i % len(images)]
        name, ext = os.path.splitext(os.path.basename(img_path))
        aug_name, aug_func = random.choice(list(TRANSFORMS.items()))

        try:
            with ImageOps.Image.open(img_path) as img:
                aug_img = aug_func(img)
                out_name = f"{name}_{aug_name}_{i}{ext}"
                aug_img.save(os.path.join(output_dir, out_name))
        except Exception as e:
            print(f"Erreur sur {img_path} : {e}")


def process_directory(directory, output_base):
    dir_images = collect_images_by_dir(directory)
    if not dir_images:
        print("Aucune image trouvée.")
        return

    max_count = max(len(imgs) for imgs in dir_images.values())
    print(f"Cible d'équilibrage : {max_count} images par catégorie.")

    for src_dir, images in dir_images.items():
        balance_folder(src_dir, images, max_count, directory, output_base)


def main():
    if len(sys.argv) != 2:
        print("Usage: uv run python Augmentation.py <image_or_directory>")
        return

    target = sys.argv[1]

    if os.path.isfile(target):
        process_single_image(target, DEFAULT_OUTPUT_DIR)
    elif os.path.isdir(target):
        process_directory(target, DEFAULT_OUTPUT_DIR)
    else:
        print(f"Erreur : '{target}' n'est ni un fichier ni un dossier valide.")


if __name__ == "__main__":
    main()
