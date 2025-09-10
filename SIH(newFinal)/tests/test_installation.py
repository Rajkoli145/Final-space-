#!/usr/bin/env python3
"""
Installation Verification Script for Autonomous Spacecraft Docking AI
Tests all core dependencies and system requirements.
"""

import sys
import importlib
import subprocess
import platform
import warnings
from typing import Dict, List, Tuple, Optional

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

class Colors:
    """ANSI color codes for terminal output"""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

class InstallationTester:
    """Tests installation and system requirements"""

    def __init__(self):
        self.results: Dict[str, bool] = {}
        self.errors: List[str] = []
        self.warnings_list: List[str] = []

    def print_header(self):
        """Print installation test header"""
        print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*60}")
        print("🚀 AUTONOMOUS SPACECRAFT DOCKING AI")
        print("   Installation Verification System")
        print(f"{'='*60}{Colors.END}\n")

    def print_section(self, title: str):
        """Print section header"""
        print(f"\n{Colors.BOLD}{Colors.BLUE}[{title}]{Colors.END}")
        print("-" * (len(title) + 2))

    def check_python_version(self) -> bool:
        """Check Python version compatibility"""
        version = sys.version_info
        required_major, required_minor = 3, 9

        is_compatible = version.major >= required_major and version.minor >= required_minor

        if is_compatible:
            print(f"{Colors.GREEN}✓{Colors.END} Python {version.major}.{version.minor}.{version.micro} - Compatible")
        else:
            print(f"{Colors.RED}✗{Colors.END} Python {version.major}.{version.minor}.{version.micro} - Requires Python {required_major}.{required_minor}+")
            self.errors.append(f"Python version {required_major}.{required_minor}+ required")

        return is_compatible

    def check_system_info(self):
        """Display system information"""
        print(f"Platform: {platform.platform()}")
        print(f"Architecture: {platform.architecture()[0]}")
        print(f"Processor: {platform.processor() or 'Unknown'}")

        # Check available memory (if psutil is available)
        try:
            import psutil
            memory = psutil.virtual_memory()
            memory_gb = memory.total / (1024**3)
            print(f"RAM: {memory_gb:.1f} GB")

            if memory_gb < 8:
                self.warnings_list.append("Less than 8GB RAM detected - training may be slow")
            elif memory_gb >= 16:
                print(f"{Colors.GREEN}✓{Colors.END} Sufficient RAM for large-scale training")
        except ImportError:
            print("RAM: Unable to detect (install psutil for memory info)")

    def check_gpu_availability(self) -> bool:
        """Check GPU availability and CUDA support"""
        gpu_available = False

        try:
            import torch
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                gpu_name = torch.cuda.get_device_name(0)
                print(f"{Colors.GREEN}✓{Colors.END} CUDA GPU detected: {gpu_name} (Count: {gpu_count})")
                print(f"  CUDA Version: {torch.version.cuda}")
                gpu_available = True
            else:
                print(f"{Colors.YELLOW}!{Colors.END} CUDA GPU not detected - will use CPU (slower training)")
                self.warnings_list.append("No GPU detected - training will be significantly slower")
        except ImportError:
            print(f"{Colors.RED}✗{Colors.END} PyTorch not installed - cannot check GPU")
            self.errors.append("PyTorch not installed")

        return gpu_available

    def check_package(self, package_name: str, import_name: Optional[str] = None,
                     min_version: Optional[str] = None) -> bool:
        """Check if a package is installed and optionally verify version"""
        if import_name is None:
            import_name = package_name

        try:
            module = importlib.import_module(import_name)

            # Get version if available
            version = "Unknown"
            for version_attr in ['__version__', 'version', '__VERSION__']:
                if hasattr(module, version_attr):
                    version = getattr(module, version_attr)
                    break

            # Version checking (basic string comparison)
            version_ok = True
            if min_version and version != "Unknown":
                try:
                    from packaging import version as pkg_version
                    version_ok = pkg_version.parse(str(version)) >= pkg_version.parse(min_version)
                except ImportError:
                    # Fallback: basic string comparison
                    version_ok = str(version) >= min_version

            if version_ok:
                print(f"{Colors.GREEN}✓{Colors.END} {package_name} ({version})")
            else:
                print(f"{Colors.YELLOW}!{Colors.END} {package_name} ({version}) - requires {min_version}+")
                self.warnings_list.append(f"{package_name} version {min_version}+ recommended")

            return True

        except ImportError as e:
            print(f"{Colors.RED}✗{Colors.END} {package_name} - Not installed")
            self.errors.append(f"{package_name} not installed: {str(e)}")
            return False

    def check_core_dependencies(self):
        """Check core ML and RL dependencies"""
        core_packages = [
            ("PyTorch", "torch", "2.0.0"),
            ("Stable-Baselines3", "stable_baselines3", "2.0.0"),
            ("Gymnasium", "gymnasium", "0.28.0"),
            ("NumPy", "numpy", "1.24.0"),
            ("SciPy", "scipy", "1.10.0"),
        ]

        success_count = 0
        for package_name, import_name, min_version in core_packages:
            if self.check_package(package_name, import_name, min_version):
                success_count += 1

        self.results['core_dependencies'] = success_count == len(core_packages)
        return self.results['core_dependencies']

    def check_visualization_packages(self):
        """Check visualization and monitoring packages"""
        viz_packages = [
            ("Matplotlib", "matplotlib", "3.6.0"),
            ("Plotly", "plotly", "5.14.0"),
            ("TensorBoard", "tensorboard", "2.12.0"),
            ("Pandas", "pandas", "2.0.0"),
        ]

        success_count = 0
        for package_name, import_name, min_version in viz_packages:
            if self.check_package(package_name, import_name, min_version):
                success_count += 1

        self.results['visualization'] = success_count >= len(viz_packages) * 0.75  # 75% success rate
        return self.results['visualization']

    def check_optional_packages(self):
        """Check optional but recommended packages"""
        optional_packages = [
            ("Weights & Biases", "wandb"),
            ("PyKep (Space Mechanics)", "pykep"),
            ("Astropy", "astropy"),
            ("ONNX", "onnx"),
            ("Jupyter", "jupyter"),
        ]

        success_count = 0
        for package_name, import_name in optional_packages:
            if self.check_package(package_name, import_name):
                success_count += 1

        self.results['optional'] = success_count >= len(optional_packages) * 0.5  # 50% success rate
        return self.results['optional']

    def test_basic_functionality(self):
        """Test basic functionality of key components"""
        print("\nTesting basic functionality...")

        try:
            # Test PyTorch basic operations
            import torch
            x = torch.randn(5, 3)
            y = torch.randn(3, 4)
            z = torch.mm(x, y)
            print(f"{Colors.GREEN}✓{Colors.END} PyTorch tensor operations working")

            # Test Stable-Baselines3 import
            from stable_baselines3 import PPO
            print(f"{Colors.GREEN}✓{Colors.END} Stable-Baselines3 PPO import successful")

            # Test Gymnasium environment creation
            import gymnasium as gym
            env = gym.make('CartPole-v1')
            obs, _ = env.reset()
            print(f"{Colors.GREEN}✓{Colors.END} Gymnasium environment creation working")
            env.close()

            self.results['functionality'] = True
            return True

        except Exception as e:
            print(f"{Colors.RED}✗{Colors.END} Functionality test failed: {str(e)}")
            self.errors.append(f"Basic functionality test failed: {str(e)}")
            self.results['functionality'] = False
            return False

    def create_test_model(self):
        """Create a simple test model to verify everything works"""
        try:
            import torch
            import torch.nn as nn
            from stable_baselines3 import PPO
            from stable_baselines3.common.env_util import make_vec_env

            print("\nCreating test spacecraft AI model...")

            # Create simple test environment
            env = make_vec_env('CartPole-v1', n_envs=1)

            # Create PPO model (similar to what we'll use for spacecraft)
            model = PPO('MlpPolicy', env, verbose=0, device='cpu')

            # Test prediction
            obs = env.reset()
            action, _states = model.predict(obs, deterministic=True)

            print(f"{Colors.GREEN}✓{Colors.END} Test AI model created and prediction successful")
            print(f"  Model device: {model.device}")
            print(f"  Action space: {env.action_space}")
            print(f"  Observation space: {env.observation_space}")

            env.close()
            self.results['test_model'] = True
            return True

        except Exception as e:
            print(f"{Colors.RED}✗{Colors.END} Test model creation failed: {str(e)}")
            self.errors.append(f"Test model creation failed: {str(e)}")
            self.results['test_model'] = False
            return False

    def print_summary(self):
        """Print installation test summary"""
        print(f"\n{Colors.BOLD}{Colors.BLUE}INSTALLATION TEST SUMMARY{Colors.END}")
        print("=" * 40)

        total_tests = len(self.results)
        passed_tests = sum(self.results.values())

        for test_name, passed in self.results.items():
            status_icon = f"{Colors.GREEN}✓{Colors.END}" if passed else f"{Colors.RED}✗{Colors.END}"
            print(f"{status_icon} {test_name.replace('_', ' ').title()}")

        print(f"\nOverall Status: {passed_tests}/{total_tests} tests passed")

        # Print warnings
        if self.warnings_list:
            print(f"\n{Colors.YELLOW}WARNINGS:{Colors.END}")
            for warning in self.warnings_list:
                print(f"{Colors.YELLOW}!{Colors.END} {warning}")

        # Print errors
        if self.errors:
            print(f"\n{Colors.RED}ERRORS:{Colors.END}")
            for error in self.errors:
                print(f"{Colors.RED}✗{Colors.END} {error}")

        # Final verdict
        critical_tests = ['core_dependencies', 'functionality']
        critical_passed = all(self.results.get(test, False) for test in critical_tests)

        if critical_passed and not self.errors:
            print(f"\n{Colors.GREEN}{Colors.BOLD}🚀 READY FOR SPACECRAFT AI DEVELOPMENT!{Colors.END}")
            print(f"{Colors.GREEN}All critical systems operational. You can start training the AI agent.{Colors.END}")
            return True
        elif critical_passed:
            print(f"\n{Colors.YELLOW}{Colors.BOLD}⚠️  MOSTLY READY{Colors.END}")
            print(f"{Colors.YELLOW}Core systems work, but some issues need attention.{Colors.END}")
            return True
        else:
            print(f"\n{Colors.RED}{Colors.BOLD}❌ INSTALLATION INCOMPLETE{Colors.END}")
            print(f"{Colors.RED}Critical issues found. Please fix errors before proceeding.{Colors.END}")
            return False

    def run_full_test(self) -> bool:
        """Run complete installation verification"""
        self.print_header()

        # System information
        self.print_section("SYSTEM INFORMATION")
        python_ok = self.check_python_version()
        self.check_system_info()
        gpu_available = self.check_gpu_availability()

        # Core dependencies
        self.print_section("CORE DEPENDENCIES")
        core_ok = self.check_core_dependencies()

        # Visualization packages
        self.print_section("VISUALIZATION PACKAGES")
        viz_ok = self.check_visualization_packages()

        # Optional packages
        self.print_section("OPTIONAL PACKAGES")
        opt_ok = self.check_optional_packages()

        # Functionality tests
        self.print_section("FUNCTIONALITY TESTS")
        func_ok = self.test_basic_functionality()
        test_model_ok = self.create_test_model()

        # Summary
        return self.print_summary()

def main():
    """Main function to run installation tests"""
    tester = InstallationTester()

    try:
        success = tester.run_full_test()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}Test interrupted by user{Colors.END}")
        sys.exit(1)
    except Exception as e:
        print(f"\n{Colors.RED}Unexpected error during testing: {str(e)}{Colors.END}")
        sys.exit(1)

if __name__ == "__main__":
    main()
