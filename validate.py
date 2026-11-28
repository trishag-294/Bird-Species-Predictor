"""Upload checks: file type, file size, and that it really is a readable image."""
import io

from PIL import Image, UnidentifiedImageError

FORMAT_TO_EXT = {"JPEG": {"jpg", "jpeg"}, "PNG": {"png"}}


class ValidationError(ValueError):
    pass


def validate_image(filename, data, cfg):
    """Raise ValidationError with a user-friendly message, or return a PIL RGB image."""
    if not data:
        raise ValidationError("File is empty")

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in cfg["allowed_types"]:
        raise ValidationError(
            f"Unsupported file type '.{ext}'. Allowed: {', '.join(cfg['allowed_types'])}"
        )

    max_bytes = cfg["max_upload_mb"] * 1024 * 1024
    if len(data) > max_bytes:
        raise ValidationError(f"File is larger than {cfg['max_upload_mb']} MB")

    try:
        img = Image.open(io.BytesIO(data))
        img.verify()  # catches truncated / fake files
        img = Image.open(io.BytesIO(data))  # verify() closes the image, reopen
    except (UnidentifiedImageError, OSError):
        raise ValidationError("File is not a valid image")

    # Check the real content, not just the name: a GIF renamed to .jpg is rejected
    if img.format not in FORMAT_TO_EXT:
        raise ValidationError(f"File content ({img.format}) is not an allowed image type")

    if min(img.size) < cfg["min_image_side"]:
        raise ValidationError(
            f"Image is too small ({img.size[0]}x{img.size[1]}); "
            f"each side must be at least {cfg['min_image_side']} px"
        )
    return img.convert("RGB")
