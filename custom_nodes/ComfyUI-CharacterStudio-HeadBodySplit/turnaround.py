import numpy as np


def sheet_boundaries(sheet):
    height, width = sheet.shape[1:3]
    pitch = width / 4
    radius = round(pitch * 0.24)
    if radius < 1:
        raise ValueError("The turnaround sheet is too narrow to contain four views.")

    # Sample the corners for the sheet backdrop. Colour distance handles
    # both black and white sheets without modifying the returned RGB pixels.
    corner = max(1, min(height, width) // 32)
    corners = np.concatenate([
        sheet[:, y:y + corner, x:x + corner, :3].reshape(len(sheet), -1, 3)
        for y in (0, height - corner)
        for x in (0, width - corner)
    ], axis=1)
    background = np.median(corners, axis=1)[:, None, None, :]
    distance = np.max(np.abs(sheet[..., :3] - background), axis=-1)
    occupied = (distance > 8 / 255).sum(axis=(0, 1))
    noise_floor = max(1, round(len(sheet) * height * 0.002))

    edges = [0]
    for index in range(1, 4):
        nominal = round(index * pitch)
        start = nominal - radius
        end = nominal + radius + 1
        counts = occupied[start:end]
        quiet = counts <= noise_floor
        changes = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
        if len(changes):
            gaps = changes.reshape(-1, 2)
            centers = gaps.mean(axis=1)
            widths = gaps[:, 1] - gaps[:, 0]
            best = np.argmax(widths - 0.4 * np.abs(centers + start - nominal))
            cut = round(centers[best])
        else:
            window = min(4, radius)
            smoothed = np.convolve(np.pad(counts, window, mode="edge"),
                                   np.ones(2 * window + 1), mode="valid")
            cut = int(np.argmin(smoothed + np.abs(np.arange(len(counts)) - radius) / end))
        edges.append(start + cut)
    return [*edges, width]


class CharacterStudioSplitTurnaroundSheet:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",) * 4
    RETURN_NAMES = ("front", "left", "back", "right")
    FUNCTION = "split"
    CATEGORY = "Character Studio"
    DESCRIPTION = ("Splits a four-view horizontal sheet at the background gaps near each "
                   "panel boundary, preserving the original pixels and view order.")

    def split(self, image):
        edges = sheet_boundaries(image.detach().cpu().numpy())
        return tuple(image[:, :, start:end, :] for start, end in zip(edges, edges[1:]))
