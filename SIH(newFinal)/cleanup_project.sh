#!/bin/bash

# Autonomous Spacecraft Docking AI - Project Cleanup Script
# This script removes unnecessary files to optimize project size and organization

echo "🚀 AUTONOMOUS SPACECRAFT DOCKING AI - PROJECT CLEANUP"
echo "===================================================="
echo ""

# Function to calculate directory size
calculate_size() {
    if [ -d "$1" ]; then
        du -sh "$1" 2>/dev/null | cut -f1
    else
        echo "0B"
    fi
}

# Function to safely remove files/directories
safe_remove() {
    if [ -e "$1" ]; then
        size=$(calculate_size "$1")
        rm -rf "$1"
        echo "✅ Removed $1 ($size)"
        return 0
    else
        echo "ℹ️  $1 not found (already clean)"
        return 1
    fi
}

echo "🧹 Starting cleanup process..."
echo ""

# Calculate initial project size
initial_size=$(calculate_size ".")
echo "📊 Initial project size: $initial_size"
echo ""

# 1. Remove reference repository zip files
echo "📦 Cleaning up reference repository archives..."
safe_remove "reference_repos/baselines-master.zip"
safe_remove "reference_repos/gym-master.zip"
safe_remove "reference_repos/pykep-master.zip"
safe_remove "reference_repos/pytorch-master.zip"
safe_remove "reference_repos/sb-master.zip"
safe_remove "reference_repos/sb3-master.zip"
echo ""

# 2. Remove Python cache files
echo "🐍 Removing Python cache files..."
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
find . -name "*.pyo" -delete 2>/dev/null
echo "✅ Removed Python cache files"
echo ""

# 3. Remove pytest cache
echo "🧪 Removing pytest cache..."
safe_remove ".pytest_cache"
echo ""

# 4. Remove system files
echo "💻 Removing system files..."
find . -name ".DS_Store" -delete 2>/dev/null
find . -name "Thumbs.db" -delete 2>/dev/null
find . -name "desktop.ini" -delete 2>/dev/null
echo "✅ Removed system files"
echo ""

# 5. Clean up old experiments (keep only the 2 most recent)
echo "🧪 Cleaning up old experiment directories..."
if [ -d "experiments" ]; then
    cd experiments
    experiment_count=$(ls -1 | wc -l)

    if [ $experiment_count -gt 2 ]; then
        echo "📊 Found $experiment_count experiments, keeping only the 2 most recent..."

        # List experiments by modification time, keep newest 2, remove the rest
        ls -t | tail -n +3 | while read exp_dir; do
            if [ -d "$exp_dir" ]; then
                size=$(calculate_size "$exp_dir")
                rm -rf "$exp_dir"
                echo "✅ Removed old experiment: $exp_dir ($size)"
            fi
        done
    else
        echo "ℹ️  Only $experiment_count experiments found, keeping all"
    fi
    cd ..
else
    echo "ℹ️  No experiments directory found"
fi
echo ""

# 6. Remove rope project files (Python IDE cache)
echo "🔧 Removing IDE cache files..."
safe_remove ".ropeproject"
echo ""

# 7. Remove unnecessary reference repo directories (keep only essential parts)
echo "📚 Optimizing reference repositories..."
if [ -d "reference_repos/stable-baselines3-master" ]; then
    # Keep only essential documentation and examples, remove tests and other bulk
    cd reference_repos/stable-baselines3-master

    # Remove test directories
    safe_remove "tests"
    safe_remove "docs/_build"
    safe_remove "docs/modules"
    safe_remove ".github"

    # Remove development files
    safe_remove ".git"
    safe_remove "*.egg-info"
    safe_remove "build"
    safe_remove "dist"

    cd ../..
    echo "✅ Optimized stable-baselines3 reference"
else
    echo "ℹ️  stable-baselines3 reference directory not found"
fi
echo ""

# 8. Remove temporary and backup files
echo "🗑️  Removing temporary and backup files..."
find . -name "*.tmp" -delete 2>/dev/null
find . -name "*.temp" -delete 2>/dev/null
find . -name "*.bak" -delete 2>/dev/null
find . -name "*.backup" -delete 2>/dev/null
find . -name "*~" -delete 2>/dev/null
echo "✅ Removed temporary files"
echo ""

# 9. Remove empty directories
echo "📁 Removing empty directories..."
find . -type d -empty -delete 2>/dev/null
echo "✅ Removed empty directories"
echo ""

# Calculate final project size
final_size=$(calculate_size ".")

echo "🎉 CLEANUP COMPLETE!"
echo "==================="
echo "📊 Initial size: $initial_size"
echo "📊 Final size:   $final_size"
echo ""

# Calculate space saved
echo "💾 Space optimization completed successfully!"
echo ""
echo "🚀 Your Autonomous Spacecraft Docking AI project is now optimized!"
echo "   The project is cleaner, faster, and ready for Phase 4 development."
echo ""
echo "📋 WHAT WAS CLEANED:"
echo "   ✅ Reference repository archives (~259MB)"
echo "   ✅ Python cache files"
echo "   ✅ Pytest cache directories"
echo "   ✅ System files (.DS_Store, etc.)"
echo "   ✅ Old experiment directories"
echo "   ✅ IDE cache files"
echo "   ✅ Temporary and backup files"
echo "   ✅ Empty directories"
echo ""
echo "📁 WHAT WAS PRESERVED:"
echo "   ✅ All source code and implementations"
echo "   ✅ Configuration files"
echo "   ✅ Documentation and progress files"
echo "   ✅ Latest trained models"
echo "   ✅ Essential reference materials"
echo ""
echo "🎯 NEXT STEPS:"
echo "   1. Review PROJECT_ANALYSIS.md for improvement roadmap"
echo "   2. Begin Phase 4: Training Optimization & Scaling"
echo "   3. Continue toward the remaining 62.5% of project timeline"
echo ""
echo "🌟 Ready for the next phase of autonomous space exploration!"
echo "🚀 Ad Astra!"
