import numpy as np
import mediapy as media

def load_video_frames(video_path):
    """
    Load video frames from a given path
    :param video_path: path to video file
    :return: numpy array of video frames
    """
    video_frames = media.read_video(video_path)
    return video_frames

def convert_to_grayscale(video_frames):
    """
    Convert an RGB video (numpy array) to grayscale.
    :param video_frames: numpy array of shape (num_frames, height, width, 3)
    :return: grayscale video as numpy array of same shape, with identical channel values
    """
    # Compute luminance using standard RGB weights
    gray = np.dot(video_frames, [0.2989, 0.5870, 0.1140])

    # Expand back to 3 channels for compatibility with mediapy display/write
    gray_video = np.repeat(gray[..., np.newaxis], 3, axis=-1)

    # Match dtype and range to original video
    gray_video = gray_video.astype(video_frames.dtype)

    return gray_video

def as_single_channel(gray_video):
    """
    Convert a video to single channel by taking only one of the RGB channels.
    :param video_frames: numpy array of shape (num_frames, height, width, 3)
    :return: single channel video as numpy array of shape (num_frames, height, width)
    """
    single_channel_video = gray_video[..., 0]
    return single_channel_video

def compute_histograms(single_channel_video, num_bins=256):
    """
    Compute histograms for each frame in the video.
    :param single_channel_video: numpy array of shape (num_frames, height, width)
    :param num_bins: number of bins for the histogram
    :return: numpy array of shape (num_frames, num_bins) containing histograms
    """
    num_frames = single_channel_video.shape[0]
    histograms = np.zeros((num_frames, num_bins), dtype=np.int32)

    for i in range(num_frames):
        hist, _ = np.histogram(single_channel_video[i], bins=num_bins, range=(0, 256))
        histograms[i] = hist

    return histograms

def l1_distance(p, q):
    """L1 distance (Manhattan)."""
    return np.sum(np.abs(p - q))

def cdf_distance(p, q):
    """Distance between cumulative histograms (1-Wasserstein distance)."""
    # Normalize to avoid scale differences
    p = p / np.sum(p)
    q = q / np.sum(q)
    cdf_p = np.cumsum(p)
    cdf_q = np.cumsum(q)
    return np.sum(np.abs(cdf_p - cdf_q))

def histogram_differences(hists, type=1):
    """
    Compute differences between consecutive histograms.
    hists: (F, bins)
    Returns: diffs array of shape (F-1,)
    """
    F = hists.shape[0]

    diffs = np.empty(F - 1, dtype=np.int32)
    if type == 1:
        for i in range(F - 1):
            diffs[i] = l1_distance(hists[i], hists[i + 1])

    elif type == 2:
        for i in range(F - 1):
            diffs[i] = cdf_distance(hists[i], hists[i + 1])

    return diffs

def main(video_path, video_type):
    """
    Main entry point for ex1
    :param video_path: path to video file
    :param video_type: category of the video (either 1 or 2)
    :return: a tuple of integers representing the frame number for which the scene cut was detected
    (i.e. the last frame index of the first scene and the first frame index of the second scene)
    """
    # Load and grayscale
    video_frames = load_video_frames(video_path)
    grayscale = convert_to_grayscale(video_frames)

    # Collapse to single channel
    single_channel = as_single_channel(grayscale)  # shape (F, H, W)

    # Per-frame histograms (256 bins for 8-bit intensity)
    hists = compute_histograms(single_channel, num_bins=256)  # shape (F, 256)

    # Differences between consecutive histograms
    diffs = histogram_differences(hists, type=video_type)  # shape (F-1,)

    # Hard cut = largest jump
    cut_idx = int(np.argmax(diffs))  # cut is between cut_idx and cut_idx+1

    last_frame_first_scene = cut_idx
    first_frame_second_scene = cut_idx + 1


    return last_frame_first_scene, first_frame_second_scene



