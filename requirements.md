# CodeFormer face restoration setup

`face_restore.py` is a command-line tool for restoring faces in one image at a time. This guide covers **Windows PowerShell** and **Ubuntu 24.04 LTS**. Each uses a project-local Python environment. Once the packages and model weights are available on disk, both modes run offline without an API key.

| Mode | Processing | Default output |
| --- | --- | --- |
| `deblur` | CodeFormer restores the central face with fidelity `0.5`. UHDM is skipped. | `<image>_deblur.png` at the original size |
| `enhance` | UHDM's ESDNet-L reduces moiré before CodeFormer restores the central face with fidelity `0.8`. A feathered face mask blends the result into the original. | `<image>_enhance.png` at the original size. Pixels outside the mask are copied from the decoded input. |

Deblur focuses on the face. Motion blur elsewhere in the frame may remain. With severely degraded inputs, the models can estimate facial details that are hard to verify against the source.

## 1. Install the prerequisites

### Windows

- Install **64-bit Python 3.12** for this setup. Open a fresh PowerShell terminal and check it with `py -3.12 --version`. [Python for Windows](https://www.python.org/downloads/windows/)
- Install **Git** if you want to clone the model repositories. You can also use the **Code → Download ZIP** option on each repository and extract it manually. [Git for Windows](https://git-scm.com/download/win)
- **VS Code** is optional. Open the folder that contains `face_restore.py` if you want to use its integrated terminal.
- A CPU is sufficient to run the CPU configuration below. An NVIDIA GPU and a compatible CUDA-enabled PyTorch build are optional. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

### Ubuntu 24.04 LTS

Run these commands in the Ubuntu terminal. They also apply to an Ubuntu 24.04 WSL shell.

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv git libgl1 libglib2.0-0t64
python3.12 --version
```

Python 3.12 runs the script, Git retrieves the model repositories, and the system libraries support the OpenCV wheel. If you download the GitHub ZIP archives, Git is optional. [Ubuntu Python setup](https://ubuntu.com/developers/docs/howto/python-setup/)

## 2. Get the model source code

Open a terminal in the folder containing `face_restore.py`. If you already have working copies in the paths below, reuse them. For a new setup, run the clone command for each missing repository.

```powershell
New-Item -ItemType Directory -Force .\modeller | Out-Null
git clone https://github.com/sczhou/CodeFormer.git .\modeller\CodeFormer
git clone https://github.com/CVMI-Lab/UHDM.git .\modeller\UHDM
```

On Ubuntu, use these commands instead.

```bash
mkdir -p modeller
git clone https://github.com/sczhou/CodeFormer.git modeller/CodeFormer
git clone https://github.com/CVMI-Lab/UHDM.git modeller/UHDM
```

| Repository | Needed for | Check this file after cloning or extracting |
| --- | --- | --- |
| [CodeFormer](https://github.com/sczhou/CodeFormer) | Both modes | `modeller/CodeFormer/inference_codeformer.py` |
| [UHDM](https://github.com/CVMI-Lab/UHDM) | `enhance` with `ENABLE_UHDM = True` | `modeller/UHDM/model/nets.py` |

When using ZIP files, name the extracted folders `CodeFormer` and `UHDM` and place them directly in `modeller`. Keep the repository contents inside those folders. The script adds CodeFormer's bundled `basicsr` and `facelib` to its Python import path at runtime.

## 3. Download the pretrained weights

Create the destination directories if needed. Save each file under its exact name. All paths are relative to the folder containing `face_restore.py`.

| Download | Purpose | Destination |
| --- | --- | --- |
| [codeformer.pth](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth) | Face restoration in both modes | `modeller/CodeFormer/weights/CodeFormer/codeformer.pth` |
| [detection_Resnet50_Final.pth](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth) | RetinaFace detection in both modes | `modeller/CodeFormer/weights/facelib/detection_Resnet50_Final.pth` |
| [parsing_parsenet.pth](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth) | Face parsing in both modes | `modeller/CodeFormer/weights/facelib/parsing_parsenet.pth` |
| [uhdm_large_checkpoint.pth](https://drive.google.com/file/d/1PyCLCytsu4F8gEk_04a8Qs7pcsHazAie/view?usp=sharing) | ESDNet-L preprocessing in `enhance` when enabled | `modeller/UHDM/pretrain_model/uhdm_large_checkpoint.pth` |

The UHDM checkpoint is listed in the authors' Quick Test table under **ESDNet-L → UHDM**. Inference requires the checkpoint and model code. You can skip the training datasets. [UHDM Quick Test](https://github.com/CVMI-Lab/UHDM#quick-test)

## 4. Set up Python in the project folder

### Windows

Run these commands once for a fresh Windows CPU environment. If the project already has a working `.venv`, continue with the BasicSR step below.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r .\modeller\CodeFormer\requirements.txt
```

### Ubuntu 24.04 LTS

Run these commands once from the project folder for a CPU setup. If you also use the project from Windows, keep a separate Ubuntu copy of the project folder so each OS has its own `.venv`.

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
./.venv/bin/python -m pip install -r modeller/CodeFormer/requirements.txt
```

### Generate the bundled BasicSR version file

After installing the dependencies, run the commands for your operating system from the project folder. Python 3.12 creates virtual environments without setuptools by default, so install it in the project's environment before running the setup script. [Python 3.12 virtual environments](https://docs.python.org/3.12/library/venv.html)

CodeFormer's setup script generates `modeller/CodeFormer/basicsr/version.py`, which both modes need. If that file already exists in your working CodeFormer copy, you can skip this step. [CodeFormer setup script](https://github.com/sczhou/CodeFormer/blob/master/basicsr/setup.py)

**Windows PowerShell**

```powershell
& .\.venv\Scripts\python.exe -m pip install setuptools
Push-Location .\modeller\CodeFormer
try {
    & ..\..\.venv\Scripts\python.exe basicsr/setup.py --version
} finally {
    Pop-Location
}
Test-Path .\modeller\CodeFormer\basicsr\version.py
```

The last command should print `True`.

**Ubuntu terminal**

```bash
./.venv/bin/python -m pip install setuptools &&
(cd modeller/CodeFormer && ../../.venv/bin/python basicsr/setup.py --version)
test -f modeller/CodeFormer/basicsr/version.py && echo "BasicSR version file found."
```

### Verify the environment

CodeFormer's requirements file installs the image-processing dependencies, including NumPy and OpenCV. The script uses the UHDM inference model from the same environment. [CodeFormer package list](https://github.com/sczhou/CodeFormer/blob/master/requirements.txt)

Check the environment before running the script. The last command for each platform imports CodeFormer's bundled BasicSR and face helper from the CodeFormer directory. A successful import prints `CodeFormer imports OK`. Run a face image through each mode in section 5 to verify inference with the downloaded weights.

```powershell
& .\.venv\Scripts\python.exe -c "import sys, torch, torchvision, cv2, numpy; print(sys.executable); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
& .\.venv\Scripts\python.exe -m pip check
Push-Location .\modeller\CodeFormer
try {
    & ..\..\.venv\Scripts\python.exe -c "import basicsr; from facelib.utils.face_restoration_helper import FaceRestoreHelper; print('CodeFormer imports OK')"
} finally {
    Pop-Location
}
```

On Ubuntu, run the same checks with the Linux interpreter.

```bash
./.venv/bin/python -c "import sys, torch, torchvision, cv2, numpy; print(sys.executable); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
./.venv/bin/python -m pip check
(cd modeller/CodeFormer && ../../.venv/bin/python -c "import basicsr; from facelib.utils.face_restoration_helper import FaceRestoreHelper; print('CodeFormer imports OK')")
```

For the CPU installation, `CUDA available: False` is expected. For optional GPU use, select your operating system, Pip, Python, and a supported CUDA build in the PyTorch selector. Install the matching `torch` and `torchvision` pair into the project's `.venv` using the selected command with that environment's Python. Check that `torch.cuda.is_available()` returns `True` and keep `DEVICE = "auto"`. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

## 5. Set the input image and run a mode

Open `face_restore.py`, set `IMAGE_PATH` at the top, and save the file. A relative path starts in the folder that contains the script. Choose one of these examples.

```python
IMAGE_PATH = "portrait.jpg"
# IMAGE_PATH = r"C:\Users\YourName\Pictures\portrait.jpg"
```

For an absolute Ubuntu path, use a value such as `IMAGE_PATH = "/home/yourname/Pictures/portrait.jpg"`. Match the filename's capitalization.

Run the mode you want from the project folder. The commands call the virtual environment's Python directly, so activation is optional.

### Windows PowerShell

```powershell
& .\.venv\Scripts\python.exe .\face_restore.py --mode deblur
& .\.venv\Scripts\python.exe .\face_restore.py --mode enhance
```

### Ubuntu terminal

```bash
./.venv/bin/python face_restore.py --mode deblur
./.venv/bin/python face_restore.py --mode enhance
```

For `portrait.jpg`, the script saves `portrait_deblur.png` or `portrait_enhance.png` beside the input image. Running the same mode again on the same input replaces the previous PNG for that mode. To process another photo, change `IMAGE_PATH`, save, and rerun the command.

## Settings in face_restore.py

| Setting | Default | What it controls |
| --- | --- | --- |
| `DEBLUR_FIDELITY` | `0.5` | CodeFormer fidelity in deblur mode |
| `DEBLUR_SCALE` | `1` | Integer output scale for deblur. `1` keeps the input dimensions. |
| `CENTER_FACE_ONLY` | `True` | Limits deblur to the central face. Enhance always uses the central face. |
| `ENHANCE_FIDELITY` | `0.8` | CodeFormer fidelity in enhance mode |
| `ENABLE_UHDM` | `True` | Applies ESDNet-L before enhancement. Set `False` to skip UHDM for inputs without visible moiré. |
| `MASK_FEATHER` | `18` | Blend transition width in pixels on the aligned 512 × 512 face crop |
| `BLEND_STRENGTH` | `1.0` | Opacity multiplier for the restored face in enhance mode |
| `DEVICE` | `"auto"` | Uses CUDA if PyTorch detects it and CPU otherwise. Set `"cpu"` or `"cuda"` to select a device explicitly. |

Fidelity is CodeFormer's `w` parameter and ranges from `0` to `1`. Lower values allow stronger reconstruction. Higher values favor the appearance of the input face. The best value depends on the image. [CodeFormer inference guide](https://github.com/sczhou/CodeFormer#quick-inference)

## Troubleshooting

| Message or symptom | What to check |
| --- | --- |
| `No module named 'torch'` or `No module named 'cv2'` | Run the import check and confirm that the path ends in `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Ubuntu. Install the dependencies into that environment if an import fails. |
| `No module named 'setuptools'` | Install setuptools using the project Python command in section 4 and rerun the BasicSR setup command. |
| `No module named 'basicsr.version'` | Run the BasicSR version file step in section 4 using the project's Python environment. |
| `File not found` | Read the missing path in the error. Check `IMAGE_PATH`, the model repository layout, and the weight filenames above. |
| Google Drive reports a download quota for UHDM | Retry the official download later or reuse an existing copy of `uhdm_large_checkpoint.pth`. While waiting, you can run `deblur` or set `ENABLE_UHDM = False` to run `enhance` with CodeFormer and the face mask only. |
| `No face detected.` | Check that the input contains a sufficiently visible face. Try the original image file if the current input is a low-resolution screenshot. |
| The script reports `cpu` | The CPU build reports this even on a computer with an NVIDIA GPU. Use the optional GPU setup if you want CUDA. |

To move the project to another PC, copy `face_restore.py` and the `modeller` folder, including the weights, then recreate `.venv` on that computer. If you set an absolute `IMAGE_PATH`, update it for the new machine. Model source folders and weight files can be reused on both systems.

Before redistributing the model code or weights, check the upstream license terms. [CodeFormer](https://github.com/sczhou/CodeFormer) · [UHDM](https://github.com/CVMI-Lab/UHDM)
