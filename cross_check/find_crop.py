"""
Usage:

    # Step 1: just see pixel gridlines, no crop line yet
    python find_crop.py photo.jpg

    # Step 2: once you've picked a candidate value, check it
    python find_crop.py photo.jpg --top 60

    # You can check any combination of edges
    python find_crop.py photo.jpg --top 60 --bottom 40 --left 30 --right 50

Every gridline label is the distance in pixels from that edge, so you can
pass it straight to the matching flag.

Output is saved as <name>_crop_preview.jpg next to the original -- open
that file and read off which gridline lines up with the boundary you want
to cut at. Re-run with that number to confirm, then use the same number
with dust_lift.py's matching crop flag (e.g. -crop-top).
"""
import argparse
import os
from PIL import Image, ImageDraw, ImageFont


def _load_font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except Exception:
        try:
            return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
        except Exception:
            return ImageFont.load_default()


def draw_crop_preview(image_path, crop_top=None, crop_bottom=None,
                      crop_left=None, crop_right=None, gridline_spacing=20):
    img = Image.open(image_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    width, height = img.size

    font = _load_font(14)
    big_font = _load_font(20)

    # Draw gridlines + distance labels every `gridline_spacing` pixels,
    # only near the edges where crops usually happen.
    band = 250  # how far in from each edge to draw gridlines
    tick = 60   # length of each gridline

    # Top and bottom: horizontal ticks along the left side
    for d in range(0, min(band, height), gridline_spacing):
        draw.line([(0, d), (tick, d)], fill='lime', width=1)
        draw.text((tick + 4, d - 6), str(d), fill='lime', font=font)

    for d in range(gridline_spacing, min(band, height) + 1, gridline_spacing):
        y = height - d
        draw.line([(0, y), (tick, y)], fill='cyan', width=1)
        draw.text((tick + 4, y - 6), str(d), fill='cyan', font=font)

    # Left and right: vertical ticks across the middle of the image.
    # Labels alternate between two rows so neighbors don't overlap.
    y0 = max(height // 2 - tick // 2, 0)
    y1 = min(y0 + tick, height - 1)

    def vertical_tick(x, d, i, color):
        draw.line([(x, y0), (x, y1)], fill=color, width=1)
        label_y = y1 + 2 + (i % 2) * 16
        draw.text((x - 6, label_y), str(d), fill=color, font=font)

    for i, d in enumerate(range(0, min(band, width), gridline_spacing)):
        vertical_tick(d, d, i, 'yellow')

    for i, d in enumerate(range(gridline_spacing, min(band, width) + 1, gridline_spacing)):
        vertical_tick(width - d, d, i, 'magenta')

    # Draw the candidate crop line(s) in red, full length, if given
    if crop_top:
        draw.line([(0, crop_top), (width, crop_top)], fill='red', width=2)
        draw.text((width // 2 - 60, crop_top + 4), f"crop-top = {crop_top}", fill='red', font=big_font)

    if crop_bottom:
        y = height - crop_bottom
        draw.line([(0, y), (width, y)], fill='red', width=2)
        draw.text((width // 2 - 60, y - 26), f"crop-bottom = {crop_bottom}", fill='red', font=big_font)

    if crop_left:
        draw.line([(crop_left, 0), (crop_left, height)], fill='red', width=2)
        draw.text((crop_left + 6, height // 3), f"crop-left = {crop_left}", fill='red', font=big_font)

    if crop_right:
        x = width - crop_right
        label = f"crop-right = {crop_right}"
        label_width = draw.textlength(label, font=big_font)
        draw.line([(x, 0), (x, height)], fill='red', width=2)
        draw.text((x - label_width - 6, height // 3), label, fill='red', font=big_font)

    root, ext = os.path.splitext(image_path)
    out_path = f"{root}_crop_preview{ext}"
    img.save(out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Preview crop lines to find the right crop values for dust_lift.py")
    parser.add_argument('image', help='Path to the image')
    parser.add_argument('--top', type=int, default=None, help='Candidate crop-top value to draw and check')
    parser.add_argument('--bottom', type=int, default=None, help='Candidate crop-bottom value to draw and check')
    parser.add_argument('--left', type=int, default=None, help='Candidate crop-left value to draw and check')
    parser.add_argument('--right', type=int, default=None, help='Candidate crop-right value to draw and check')
    parser.add_argument('--spacing', type=int, default=20, help='Gridline spacing in pixels (default 20)')
    args = parser.parse_args()

    out_path = draw_crop_preview(args.image, args.top, args.bottom,
                                 args.left, args.right, args.spacing)
    print(f"Saved preview to: {out_path}")
    print("Gridlines: green = from top, cyan = from bottom,")
    print("           yellow = from left, magenta = from right.")
    print("Find the gridline that sits right at the boundary you want to cut at --")
    print("that number is the value for the matching crop flag.")


if __name__ == '__main__':
    main()