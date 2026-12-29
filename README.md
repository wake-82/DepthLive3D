# DepthLive3D 

![Icon](https://raw.githubusercontent.com/wake-82/DepthLive3D/refs/heads/main/icon.ico)<BR>
[한국어](https://github.com/wake-82/DepthLive3D/blob/main/README_ko.md)


## What is DepthLive3D?
![preview](./preview.png)
DepthLive3D is a free program that uses AI-based depth mapping to convert your live PC screen into 3D in real time, alongside offline 2D-to-3D video file conversion. Choose the output that suits your device: view it in a VR headset through OpenXR, or output Half SBS, Full SBS, or Top-and-Bottom 3D to a 3D TV, AR glasses, or a 3D monitor. Anaglyph output for red-cyan glasses is also supported.

## 3D Conversion Sample Video

[Big Buck Bunny](https://youtu.be/GoZfcv_eMXA)
- 2D Source 720p, VDA-S Stream, Depth Resolution 630, 3D Strength 2.0, Convergence 0.5, Auto Mode, Fast Inpaint, Depth Linear Compression OFF

[Camel Demo](https://youtu.be/2lOhxtOKalw?si=cLFCvIuXstRVbHc9)
- VDA-S, Depth Resolution 630, 3D Strength 3.0, Convergence 0.5, Edge Fix 1, Flicker Reduction OFF, Depth AA OFF, Depth Linear Compression ON, Medium Inpaint (Conversion 3D Only)

## Updates

**Version 3.6 Update Notes**<br>

**■ Common**
* Added NVIDIA VFX upscaling and frame interpolation. These features require an NVIDIA RTX 20 series or later graphics card and graphics driver version 570.65 or later.
  * Note 1: Upscaling is supported on RTX 20 series or later, while frame interpolation requires RTX 40 series or later.
  * Note 2: Upscaling is not available in PC mode because it is difficult to implement with the current capture architecture.
  * Note 3: Upscaling and frame interpolation increase input latency. Using both at the same time is not recommended.
  * Note 4: Using upscaling or frame interpolation with real-time 3D conversion increases the GPU load. We recommend using 720p or 1080p resolution with inpaint mode turned off.
* UI options no longer change when you scroll with the mouse wheel.
* Fixed an issue where the program would be minimized or appear off to the left side of the screen.

**■ Live3D**
![preview](./cinema3d_preview.png)
* Added immersive 3D Cinema and 2D Cinema backgrounds for OpenXR. Inside the theater, you can change your seat by holding the grip button on your Quest controller and moving the controller up or down.
* Added an option to view the OpenXR screen while lying down, and an option to grab and move the screen with the grip button.

## Requirements

- **OS:** Windows 10/11 (64-bit)
- **GPU:** NVIDIA GPU with CUDA support
  - GTX 10xx series (Pascal) through RTX 40xx series → CUDA 12.6
  - RTX 50xx series (Blackwell) or newer → CUDA 12.8
  - The installer detects your GPU automatically, so you don't need to pick a CUDA version yourself.
- **NVIDIA Driver:** Latest driver recommended (required for CUDA 12.6 / 12.8 support)
- **Python:** 3.12
- **Git:** Latest version 
- **Disk space:** ~10 GB free (for PyTorch, models, and dependencies)
- **VR headset (optional):** OpenXR-compatible headset, if using VR output
  
---
## DepthLive3D Windows 10 & 11 Quick Installation Guide

1. Download the DepthLive3D installation files from the Releases page and extract them to C:\DepthLive3D.
https://github.com/wake-82/DepthLive3D/releases/tag/VR

2. Install the Microsoft Visual C++ Redistributable x64 package first (vc_redist.x64.exe):
https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170

3. Apply the `enable_long_path.reg` registry file, then restart your computer.
   Long path support in Windows is required to use torch.compile and TensorRT reliably.
   (If you only plan to use the Lite installer without those two features, you can skip this step.
   You can apply it later when you decide to install them.)
https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation?tabs=registry

4. Choose one of the two installers and run it:
   - `DepthLive3D-Install-Full.bat` : installs everything, including torch.compile and TensorRT.
   - `DepthLive3D-Install-Lite.bat` : installs everything EXCEPT torch.compile and TensorRT.
     (Recommended if you do not need those accelerators, or if you want a shorter and simpler installation.)

5. Once the installation is complete, run the `Run.bat` file.

6. Select Converted 3D to convert video files, or Live 3D to convert your computer screen to 3D in real time.

※ Note
1. If you installed the Lite version, or if TensorRT or torch.compile failed to install in the Full version,
you can install or reinstall them at any time by running install_tensorrt.bat or install_torch_compile.bat
(in the same folder as the installer). No reinstallation of DepthLive3D is needed.
(Note: TensorRT is not supported on GTX 10-series graphics cards, so it is normal for it to remain disabled on those GPUs.)

2. When torch.compile or TensorRT is turned on, the conversion may not start right away after you press start.
The program is creating an optimized cache file for your model and input size, which can take anywhere from a few seconds to several minutes. Once it is finished, the conversion starts automatically.
This does not mean the program has crashed or stopped responding. Please wait until it completes.
The cache is reused afterwards, so later runs start much faster. (A new cache is created when the input size changes, for example when letterbox removal is toggled.)

3. NVIDIA VFX requires an NVIDIA RTX 20 series or newer graphics card and graphics driver version 570.65 or later.
If NVIDIA VFX was not installed during the DepthLive3D setup, you can install it separately later by running Install_Nvidia VFX.bat once these requirements are met.

---

## Live 3D Options
![preview](./live3d_preview.png)
- **Mode** — Selects between OpenXR, PC, Dual-Monitor 3D Output, and Live Player modes.
Choose OpenXR for VR devices, and PC or Dual-Monitor 3D Output for 3D TV, AR glasses, or standard monitors.
Choose Live Player to watch video files converted to 3D in real time. To watch on a VR device, set the 3D format to OpenXR.
Note that Dual-Monitor 3D Output mode requires an external monitor or a virtual monitor.
- **Process Size** — Sets the capture resolution. 720p or 1080p is recommended.
- **Target FPS** — Sets the capture frame rate. You can choose between 30 and 60. If the frame rate is unstable, try switching to 30.
- **Input Monitor** — Selects which monitor to capture. Set to `0` for the main monitor.
- **Output Monitor** — Enabled in Dual-Monitor 3D Output mode.<br> Select the monitor to capture in Input Monitor, and select the monitor to display the 3D conversion output in Output Monitor.
- **Dynamic Resolution Auto Adjust** — Automatically adjusts the resolution dynamically based on the Process Size setting. Enabling this skips resizing and improves frame rate.
- **CPU Performance** — Selects how many CPU cores to use. Setting this to "High" does not always improve performance — try each mode to find the best setting for your system.
- **Low VRAM Mode** — Enable this option if the VR screen freezes or the background flickers due to insufficient GPU VRAM. Note that enabling this will reduce the frame rate. 
<br>Additionally, since this mode uses only the most recent frame, it offers the fastest screen response time. Therefore, if game responsiveness is important to you, enabling this mode can be advantageous. 
- **torch.compile** — Enabling this option speeds up inference for the depth map and inpaint models, which improves conversion speed.To use it, you must install torch.compile support separately.
<br>※ Note: Fast Inpaint does not use an AI model, so enabling this option will not make Fast Inpaint any faster.
- **TensorRT** — Creates optimized cache files to run the depth model and the Light Inpaint and Medium Inpaint models faster. The first run takes extra time to create the cache for each video resolution. If torch.compile is also enabled, TensorRT takes priority. Supported on RTX 2000 series and newer.
※ Note: Fast Inpaint does not use an AI model, so enabling this option will not make Fast Inpaint any faster.
※ Note: The VDA model achieves maximum conversion speed only when both torch.compile and TensorRT are enabled.
- **Hybrid** — TensorRT accelerates the depth model, while torch.compile accelerates the inpaint models. When both the depth model and the inpaint models are accelerated, Hybrid mode gives the fastest conversion speed. Both torch.compile and TensorRT must be available to use this mode.
※ Note: Fast Inpaint does not use an AI model, so Hybrid mode will not make Fast Inpaint any faster.
- **Auto Mode** — When enabled, Edge Fix and Flicker Reduction are automatically set to optimal values based on the 3D Strength value.
- **3D Format** — Enabled in PC mode. Select the 3D output format that matches your device.
- **3D Strength** — Adjusts the strength of the 3D effect. Higher strength increases artifacts and depth map flickering. You can adjust this in real time using the `[` and `]` keys.
- **Convergence** — Adjusts how much the screen appears to pop out or recede. At `0.0`, the background is flat and the foreground pops out. At `1.0`, the background appears deeper and the foreground recedes into the screen. `0.5` is a balanced midpoint between the two.
- **Edge Fix** — Expands the edges of foreground objects. As 3D Strength increases, foreground shapes may distort — Edge Fix helps correct this.
- **Flicker Reduction** — Smooths out depth map flickering by blending frames. Higher values reduce flickering but can introduce ghosting/afterimages, which may cause eye or brain fatigue.
- **Preserve Screen Border** — When enabled, protects the edges of the screen. Recommended when using a high 3D Strength value.
- **Depth Models** - You can choose from three depth models: Zipdepth, Distill-Any-Depth, and VDA. Zipdepth is lightweight and fast, while VDA is heavier but offers superior temporal consistency. Distill-Any-Depth serves as a well-balanced middle ground.
- **Depth Resolution** — Adjusts the resolution of the depth map. Higher resolution improves 3D quality but reduces frame rate.
- **Method** — Choose between Normal and Inpaint. The Normal method provides standard, fast conversion, while Fast Inpaint, Light Inpaint Stream is slower but delivers higher 3D video quality. (Video-model Light / Medium Inpaint are available in Conversion 3D only.)
- **Inpaint Resolution** — Sets the resolution at which the Light Inpaint and Medium Inpaint models run. Lower values are faster, higher values preserve more detail. Not applied to Fast Inpaint.
- **Depth AA** — Applies anti-aliasing to the depth map to smooth out its edges. Recommended when using the VDA model.
- **Depth Linear Compression** — Compresses the depth range to reduce inpaint holes (band artifacts) at foreground and background edges. 
- **FPS Display** — Displays the current average conversion FPS on screen.
- **Full SBS Screen Size** — Designed for AR glass users. Adjusts the screen size when outputting in Full SBS (fsbs).
- **VR Screen Options** — Configure screen size, height, distance, center position, background and screen reset.
- **Keyboard Hotkeys** — Assign shortcut keys for each option.
- **Letterbox Remove Toggle** — Automatically detects and removes letterboxing. This removes artifacts that can appear above and below the letterbox bars in letterboxed videos. Quest users can toggle this via controller input; other headsets must assign a keyboard shortcut. Make sure to turn this OFF when you're done, to prevent malfunctions.
- **Depth Map Preview** — Displays the corrected depth map instead of the 3D output. Toggle in real time via a hotkey.
- **Mouse Cursor** — Adjust the size and color of the mouse cursor used for controller input.
  - **Auto Hide** — When enabled, the mouse cursor is automatically hidden during video playback.
  - **Show Cursor** — Hides the in-app mouse cursor if a duplicate cursor appears in Virtual Desktop.
- **Color Correction** — Adjusts output colors, excluding Anaglyph modes. Useful for brightening the image, as 3D monitors tend to reduce screen brightness.
- **Reset Settings** — Restores all settings to their default values.
- **Start 3D Conversion / Stop** — Starts or stops the program. You can also hold the `ESC` key for 2 seconds to exit the program.

> Any option that does not prompt a "restart required" notice can be adjusted in real time while the program is running.

---

## Conversion 3D Options
![preview](./conversion3d_preview.png)
- **Input File** — Select a video file. Selecting a folder will sequentially convert all videos inside it.
- **Depthmap Input File** — Select both the original video and a depthmap video to skip depthmap generation and start conversion immediately.
- **Output Folder** — Select the destination folder where converted files will be saved.
- **Preset** — Save and load your custom 3D settings.
- **Output Format** — Select the 3D output format.
- **3D Options** — Please refer to the Live 3D options documentation.
- **Extract Raw Depthmap** — When checked, exports and saves the raw depthmap video alongside the output file.
- **Extract Corrected Depthmap** - You can extract depth map videos with edge fix and flicker reduction applied.<br> Use this for debugging to inspect the results.
- **Screen Border Protection** — Please refer to the Live 3D options documentation.
- **Use FP16** — When checked, processes using FP16; when unchecked, generates depthmaps using FP32.<br> FP16 offers faster processing speeds, whereas FP32 provides slightly higher precision.
- **Auto Mode** — When checked, automatically applies optimized parameters based on the 3D depth strength.
- **Video Codec** — Selects the video encoding codec.<br> libx uses CPU processing, while nvenc utilizes NVIDIA GPU acceleration for faster conversion speeds.
- **Resize Resolution** — Changes the resolution of the video prior to conversion.
- **MKV HDR Normalize** — When checked, re-encodes HDR video into a standard video format before starting the conversion process.
- **Auto Letterbox Crop** — Automatically detects and crops top and bottom letterboxes.<br> Note that detection may fail if text or subtitles overlap the letterbox area.
- **Pad to 16:9** — Pads non-16:9 videos with letterboxes to conform to a 16:9 aspect ratio.<br> Recommended for use in conjunction with Auto Letterbox Crop.
- **Sound Booster** — When enabled, amplifies the audio volume by 400% during conversion.
- **Schedule PC Shutdown After Conversion** — Shuts down the computer 5 minutes after all conversions are completed. Uncheck the option within those 5 minutes to cancel.
- **Start Time, End Time** — When enabled, allows specifying a custom time frame to convert a specific clip of the video.
- **Start / Stop Buttons** — Starts or halts the video conversion process.

---

## Live Player Options
![preview](./player_preview.png)
Live Player is a mode that plays a video file while converting it to 3D in real time.

- **Select File** — Select the video file to play.
- **Select Subtitle** — When you select a video, a subtitle file in the same folder is selected automatically.
- **3D Format** — Choose from hsbs, fsbs, tb, anaglyph, or openxr.
- **Method** — In addition to the standard methods, you can choose Light Inpaint (video model), which is available only in Live Player.

### Subtitle Settings
- **Subtitle Font** — Choose from the fonts installed on your system.
- **Subtitle Size** — Adjusts the size of the subtitles.
- **Subtitle Pop-out** — The higher the value, the further the subtitles float in front of the screen.
- **Font Background (Black)** — Sets the opacity of the black background behind the subtitles. `0` is no background, and `1` is solid black.

### Keyboard Hotkeys

| Key | Action |
|---|---|
| **Space** | Play / Pause |
| **← / →** | Seek back / forward 5 seconds |
| **↑ / ↓** | Volume up / down |

### On-screen Control Bar
- **3D Panel** — 3D adjustment options (3D Strength, Convergence, Edge Fix, Flicker Reduction, etc.).
- **☰ Menu Panel** — Options for showing FPS and subtitles, and for adjusting subtitle sync and audio sync.
- **X** — Stops the 3D conversion and closes the player window.

---

## Audio Sync

- Used to fix audio sync issues after 3D video conversion. Adjust the delay value to advance or delay the audio for proper sync.

---

## Controller Guide (Meta Quest series controllers)

| Input | Function |
|---|---|
| Analog stick (up/down) | Mouse scroll |
| Analog stick (left/right) | Adjust 3D Strength |
| Analog stick button | Recenter view |
| Trigger button | Left mouse click |
| Grip button | Hold the grip button and move the controller left/right to adjust screen size, or up/down to adjust screen distance. |
| A / X button | Right mouse click |
| B / Y button | Toggle Letterbox Remove ON/OFF |
| Trigger + A / X button (Hold 2s) | Open Windows Touch Keyboard |

---

## QnA

**Q: The letterbox removal feature isn't working.**<br> 
A: If there is text inside the letterbox or the resolution is not the standard 16:9 aspect ratio, the letterbox may not be recognized.

**Q: I only see a black screen on streaming sites like Netflix or Disney+.**<br>
A: Screen capture is blocked due to DRM protection policies.<br> Try disabling hardware acceleration in your web browser settings.

**Q: The game screen is cropped or displaying incorrectly.**<br>
A: Because this app relies on screen capture, full-screen mode may not work properly.<br> Try changing the game's display settings to 'Windowed' or 'Borderless Windowed' mode.

**Q: My mouse cursor looks weird, or it disappears when I hover over something clickable.**<br>
A: Go to 'Mouse pointer style and color' in Windows Settings and reset it to the default cursor.<br> It should display normally now.

**Q: The mouse cursor isn't moving.**<br>
A: If you are running a program that requires administrator privileges, the controller's mouse cursor will not work.<br> Please use your computer mouse to close the program.

**Q: An error occurs as soon as conversion starts when the NVENC codec is selected.**<br>
A: Driver compatibility for FFmpeg's NVENC codec varies depending on the build version. Please update to the latest NVIDIA graphics driver.

**Q: Anaglyph output in PC mode does not work when using Virtual Desktop.**<br>
A: Anaglyph output in PC mode does not support 3D rendering in virtual display environments like Virtual Desktop. However, by switching to Output mode, you can display the anaglyph screen in Virtual Desktop.

**Q: How do I use the Dual-Monitor 3D Output mode?**<br>
A: This mode requires two monitors in total: one for capture and one for output.<br>
Setup Preparation: If you lack physical monitors, add a second display using a virtual display driver, an HDMI dummy plug, or Virtual Desktop's virtual display feature.<br>
Configuration: Set your Windows display settings to Extend, then select different monitors for input and output in the program. (e.g., Input: Monitor 0 / Output: Monitor 1)<br>
Important: Do not assign the same monitor to both input and output.

**Q: A black line appears on the screen in Fast Inpaint mode.**<br>
A: Disabling the 'Screen Border Protection' option will resolve the issue.

**Q: What is the difference between Light Inpaint and Light Inpaint Stream methods?**<br>
A: Light Inpaint uses a video-specific neural network model, whereas Light Inpaint Stream utilizes an image-based neural network model for real-time 3D conversion. Since the video-specific model offers superior conversion quality, we recommend choosing Light Inpaint when converting video files.

**Q: In Live3D, when torch.compile or TensorRT is enabled and letterbox removal is turned on, the screen appears to freeze.**<br>
A. It is not frozen. Removing the letterbox crops the frame and changes the depth model's input size, so torch.compile is recompiling, or TensorRT is building a new engine, for the new size. Depending on the model, this takes about 1–2 minutes with torch.compile and can take a few minutes with TensorRT. Once it finishes, the video resumes automatically. If the screen is still frozen after several minutes, turn letterbox removal off again and wait a moment, the video will resume playing.

**Q: In OpenXR mode, the screen zooms in and out randomly or drifts far away.**<br>
A: Please disable the Hand Tracking feature on your VR headset to prevent this malfunction.

---

## Credits (Acknowledgements)

This project uses source code from [IW3](https://github.com/nagadomi/nunif/) (MIT License).<br>
This project uses source code from [ZipDepth](https://github.com/fabiotosi92/ZipDepth) (MIT License).<br>
This project uses source code from [Distill-Any-Depth](https://github.com/Westlake-AGI-Lab/Distill-Any-Depth) (MIT License).<br>
This project uses source code from [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Apache 2.0 License, Copyright 2024 Depth Anything Authors).<br>
This project uses source code from [Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) (Apache 2.0 License, Copyright 2025 ByteDance).<br>
This project uses source code from [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/main) (Apache 2.0 License, Copyright 2025 The Depth Anything 3 Team).<br>
This project uses source code from [iw3-inpaint](https://github.com/Rowan3D/iw3-inpaint) (MIT License).<br>
This project uses source code from [iw3-lowres](https://github.com/Rowan3D/iw3-lowres) (MIT License).<br>



See `THIRD_PARTY_LICENSES/` for the full license texts of the above.

Built with the help of:
- [PyTorch](https://pytorch.org/) — BSD-style license
- [PySide6](https://doc.qt.io/qtforpython/) — LGPLv3
- [dxcam](https://github.com/ra1nty/dxcam) — MIT License
- [OpenCV (opencv-python)](https://opencv.org/) — Apache 2.0 License, Copyright 2026 OpenCV team
- [NumPy](https://numpy.org/) — BSD License
- [PyOpenGL](http://pyopengl.sourceforge.net/) — BSD License
- [pyopenxr](https://github.com/cmbruns/pyopenxr) — Apache 2.0 License, Copyright 2021 Christopher Bruns
- [glfw](https://www.glfw.org/) — zlib/libpng License
- [pywin32](https://github.com/mhammond/pywin32) — PSF License
- [winsdk](https://github.com/pywinrt/python-winsdk) — MIT License
- [psutil](https://github.com/giampaolo/psutil) — BSD-3-Clause License
- [triton-windows](https://github.com/woct0rdho/triton-windows) — MIT License
- [FFmpeg](https://ffmpeg.org/) — invoked as an external executable;<br>
  builds fetched from https://github.com/BtbN/FFmpeg-Builds are licensed GPL v3
- [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) — Proprietary License (NVIDIA Software License Agreement)<br>
  Optional acceleration component. Installing `tensorrt_cu12` via the installer accepts the NVIDIA TensorRT license.<br>
  License: https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html
- [nvidia-vfx-python-samples](https://github.com/NVIDIA-Maxine/nvidia-vfx-python-samples) — SPDX-License-Identifier: MIT
- [PyAV](https://github.com/PyAV-Org/PyAV) — BSD-3-Clause License<br>
  Python bindings for FFmpeg. The Windows wheels bundle their own FFmpeg libraries.
- [python-sounddevice](https://github.com/spatialaudio/python-sounddevice) — MIT License<br>
  Python bindings for PortAudio (MIT-style license). The Windows wheels bundle PortAudio.

Full license texts for each third-party library are included in the THIRD_PARTY_LICENSES/ folder.

## References
This project's stereo generation approach is inspired by:
> Hachaj, T. (2023). Adaptable 2D to 3D Stereo Vision Image Conversion Based on a
> Deep Convolutional Neural Network and Fast Inpaint Algorithm.
> *Entropy*, 25(8), 1212. https://doi.org/10.3390/e25081212

The dubois-anaglyph 3D format is based on the least-squares projection method:
> Dubois, E. (2001). A projection method to generate anaglyph stereo images.
> *Proc. IEEE Int. Conf. Acoustics, Speech, and Signal Processing (ICASSP)*, Salt Lake City, UT, vol. 3, pp. 1661–1664.
>
> Dubois, E. (2009, March). Conversion of a Stereo Pair to Anaglyph with the Least-Squares
> Projection Method. University of Ottawa. https://www.site.uottawa.ca/~edubois/anaglyph/

## 3D Demo Video – 2D Source: Big Buck Bunny
© 2008 Blender Foundation / https://peach.blender.org/

Licensed under the Creative Commons Attribution 3.0 (CC BY 3.0) license.

Original: https://www.bigbuckbunny.org
License: https://creativecommons.org/licenses/by/3.0/

Demo video has been converted from 2D to 3D using DepthLive3D.

## 3D Cinema
"Low Poly Cinema" by b000f, CC BY 4.0 (modified)<br>
https://sketchfab.com/3d-models/low-poly-cinema-b7e7bdff0f0446b49c8c43643b160dd3<br>
https://creativecommons.org/licenses/by/4.0/<br>
Updated the EXIT signage and lighting, and rendered in 360°.<br>

## Next update

