# Save as check_dependencies.py
print("Checking all dependencies...\n")

dependencies = {
    'librosa': 'Audio processing',
    'numpy': 'Numerical computing',
    'sklearn': 'Machine learning (scikit-learn)',
    'tensorflow': 'Deep learning (CNN)',
    'matplotlib': 'Plotting',
    'seaborn': 'Statistical visualization',
    'pandas': 'Data manipulation',
    'scipy': 'Scientific computing',
    'tkinter': 'GUI (built-in with Python)'
}

all_good = True

for module, description in dependencies.items():
    try:
        if module == 'sklearn':
            import sklearn
        elif module == 'tkinter':
            import tkinter
        else:
            __import__(module)
        print(f"✓ {module:15} - {description}")
    except ImportError as e:
        print(f"❌ {module:15} - MISSING! ({description})")
        all_good = False

if all_good:
    print("\n🎉 All dependencies installed successfully!")
    print("You're ready to run the pipeline!")
else:
    print("\n⚠ Some dependencies are missing. Please install them.")