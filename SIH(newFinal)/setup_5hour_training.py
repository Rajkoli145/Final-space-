#!/usr/bin/env python3
"""
🚀 5-Hour Training Setup Script
Quick setup and dependency check for autonomous training session

Run this first on your training laptop to ensure everything is ready
for the 5-hour training session.

Usage: python3 setup_5hour_training.py
"""

import os
import sys
import subprocess
import importlib
import platform
from datetime import datetime

def check_python_version():
    """Check if Python version is sufficient."""
    version = sys.version_info
    print(f"📋 Python Version: {version.major}.{version.minor}.{version.micro}")

    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print("❌ Python 3.7+ required")
        return False
    else:
        print("✅ Python version OK")
        return True

def check_system_info():
    """Display system information."""
    print(f"📋 System Information:")
    print(f"   Platform: {platform.platform()}")
    print(f"   Architecture: {platform.architecture()[0]}")
    print(f"   Processor: {platform.processor()}")
    print(f"   Machine: {platform.machine()}")

def check_disk_space():
    """Check available disk space."""
    try:
        import shutil
        free_bytes = shutil.disk_usage(".")[2]
        free_gb = free_bytes / (1024**3)
        print(f"📋 Disk Space: {free_gb:.1f} GB free")

        if free_gb < 2.0:
            print("⚠️  Warning: Less than 2GB free space available")
            print("   Training may fail if disk becomes full")
            return False
        else:
            print("✅ Sufficient disk space")
            return True
    except Exception as e:
        print(f"⚠️  Could not check disk space: {e}")
        return True

def check_memory():
    """Check available memory."""
    try:
        import psutil
        memory = psutil.virtual_memory()
        print(f"📋 Memory: {memory.total / (1024**3):.1f} GB total, {memory.available / (1024**3):.1f} GB available")

        if memory.total < 4 * (1024**3):  # Less than 4GB
            print("⚠️  Warning: Less than 4GB total memory")
            print("   Training may be slower or fail with large batches")
            return False
        else:
            print("✅ Sufficient memory")
            return True
    except ImportError:
        print("⚠️  psutil not installed, cannot check memory")
        return True
    except Exception as e:
        print(f"⚠️  Could not check memory: {e}")
        return True

def install_package(package):
    """Install a Python package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False

def check_and_install_dependencies():
    """Check and install required dependencies."""
    required_packages = {
        'torch': 'torch>=1.9.0',
        'numpy': 'numpy>=1.21.0',
        'psutil': 'psutil>=5.8.0'
    }

    optional_packages = {
        'matplotlib': 'matplotlib>=3.3.0',
        'torchvision': 'torchvision>=0.10.0'
    }

    print("📋 Checking Dependencies:")

    # Check required packages
    missing_required = []
    for package, pip_name in required_packages.items():
        try:
            importlib.import_module(package)
            print(f"✅ {package} - installed")
        except ImportError:
            print(f"❌ {package} - missing")
            missing_required.append(pip_name)

    # Check optional packages
    missing_optional = []
    for package, pip_name in optional_packages.items():
        try:
            importlib.import_module(package)
            print(f"✅ {package} - installed (optional)")
        except ImportError:
            print(f"⚠️  {package} - missing (optional)")
            missing_optional.append(pip_name)

    # Install missing packages
    if missing_required:
        print(f"\n🔧 Installing required packages: {missing_required}")
        for package in missing_required:
            print(f"Installing {package}...")
            if install_package(package):
                print(f"✅ {package} installed successfully")
            else:
                print(f"❌ Failed to install {package}")
                return False

    if missing_optional:
        print(f"\n🔧 Optional packages missing: {missing_optional}")
        response = input("Install optional packages? (y/n): ").lower()
        if response == 'y':
            for package in missing_optional:
                print(f"Installing {package}...")
                if install_package(package):
                    print(f"✅ {package} installed successfully")
                else:
                    print(f"⚠️  Failed to install {package} (optional)")

    return True

def check_pytorch_cuda():
    """Check PyTorch and CUDA availability."""
    try:
        import torch
        print(f"📋 PyTorch: {torch.__version__}")

        if torch.cuda.is_available():
            print(f"✅ CUDA Available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA Version: {torch.version.cuda}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
            return True
        else:
            print("⚠️  CUDA not available - will use CPU (slower training)")
            return True
    except ImportError:
        print("❌ PyTorch not installed")
        return False
    except Exception as e:
        print(f"⚠️  Error checking PyTorch: {e}")
        return True

def check_training_files():
    """Check if training files are present."""
    required_files = [
        'autonomous_5hour_training_test.py',
        '5HOUR_TRAINING_INSTRUCTIONS.md'
    ]

    print("📋 Training Files:")
    all_present = True

    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - missing")
            all_present = False

    return all_present

def create_test_model():
    """Create a simple test to verify PyTorch functionality."""
    try:
        import torch
        import torch.nn as nn

        # Simple test model
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 1)
        )

        # Test forward pass
        x = torch.randn(1, 10)
        y = model(x)

        # Test backward pass
        loss = y.mean()
        loss.backward()

        print("✅ PyTorch functionality test passed")
        return True

    except Exception as e:
        print(f"❌ PyTorch functionality test failed: {e}")
        return False

def power_settings_reminder():
    """Remind user about power settings."""
    print("\n⚡ IMPORTANT: Power Settings")
    print("Before starting 5-hour training:")
    print("1. Plug in your laptop")
    print("2. Disable sleep/hibernate mode")
    print("3. Set screen timeout to 'never' or very long")
    print("4. Close unnecessary applications")
    print("5. Ensure stable internet (for initial setup only)")

def run_setup():
    """Run complete setup check."""
    print("🚀 5-HOUR TRAINING SETUP CHECK")
    print("=" * 50)
    print(f"Setup Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    checks_passed = 0
    total_checks = 0

    # System checks
    checks = [
        ("Python Version", check_python_version),
        ("Disk Space", check_disk_space),
        ("Memory", check_memory),
        ("Dependencies", check_and_install_dependencies),
        ("PyTorch & CUDA", check_pytorch_cuda),
        ("Training Files", check_training_files),
        ("PyTorch Functionality", create_test_model)
    ]

    print("Running setup checks...")
    print()

    for check_name, check_func in checks:
        print(f"🔍 {check_name}:")
        try:
            if check_func():
                checks_passed += 1
            total_checks += 1
        except Exception as e:
            print(f"❌ {check_name} failed with error: {e}")
            total_checks += 1
        print()

    # System info
    check_system_info()
    print()

    # Power settings reminder
    power_settings_reminder()
    print()

    # Final summary
    print("=" * 50)
    print("📊 SETUP SUMMARY")
    print("=" * 50)
    print(f"Checks Passed: {checks_passed}/{total_checks}")

    if checks_passed >= total_checks - 1:  # Allow 1 optional check to fail
        print("✅ SETUP COMPLETE - Ready for 5-hour training!")
        print()
        print("🚀 To start training, run:")
        print("   python3 autonomous_5hour_training_test.py")
        print()
        print("📖 For detailed instructions, see:")
        print("   5HOUR_TRAINING_INSTRUCTIONS.md")
        return True
    else:
        print("❌ SETUP INCOMPLETE - Please fix issues before training")
        print()
        print("Missing critical components. Training may fail.")
        return False

def main():
    """Main execution."""
    success = run_setup()
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
