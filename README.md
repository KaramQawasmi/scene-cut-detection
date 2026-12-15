# Scene Cut Detection

Finds the frame where a video switches from one scene to another by comparing the brightness histograms of consecutive frames.

![L1 histogram difference with one clear peak at the cut](images/l1_hard_cut.png)

## How it works

1. Read the video and convert each frame to grayscale.
2. Compute a 256-bin histogram per frame.
3. Measure the distance between each pair of neighbouring histograms.
4. Report the pair with the largest jump as the cut.

Two distances are available:

| Type | Distance | Best for |
|---|---|---|
| `1` | L1 between raw histograms | Plain hard cuts |
| `2` | L1 between cumulative histograms (CDF) | Videos whose intensities also shift or are quantized |

The choice matters. On this video, L1 picks a false cut at frame 34, while the CDF distance finds the real one at frame 174:

| L1 (wrong) | CDF (correct) |
|---|---|
| ![L1 picks frame 34](images/l1_fails_video3.png) | ![CDF picks frame 174](images/cdf_video3.png) |

## Usage

```bash
pip install -r requirements.txt   # reading video also needs ffmpeg
```

```python
from scene_cut import main

last_frame, first_frame = main("video.mp4", video_type=2)
```

## Limitations

It always returns exactly one cut, so it expects a video with two scenes.

---
Built for the Image Processing course (67829) at the Hebrew University of Jerusalem.
