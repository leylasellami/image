"""
Static verification of CNN module structure.
Checks all files exist, imports correctly (syntax only), and reports build status.
"""
import os
import sys
import importlib.util

def check_file_exists(filepath):
    """Check if file exists."""
    exists = os.path.exists(filepath)
    status = "[OK]" if exists else "[MISSING]"
    print(f"  {status} {os.path.basename(filepath)}")
    return exists

def check_syntax(filepath):
    """Check Python syntax without executing."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            compile(f.read(), filepath, 'exec')
        print(f"    [OK] Syntax check")
        return True
    except SyntaxError as e:
        print(f"    [ERROR] Syntax error: {e}")
        return False

def main():
    cnn_dir = "backend/engine/ml/cnn"
    base_dir = os.path.join(os.path.dirname(__file__), cnn_dir)
    
    print("=" * 70)
    print("  CNN MODULE - BUILD VERIFICATION")
    print("=" * 70)
    print(f"\nChecking directory: {base_dir}\n")
    
    # Required files
    required_files = [
        '__init__.py',
        'config.py',
        'dataset_loader.py',
        'patch_extractor.py',
        'preprocessing.py',
        'model.py',
        'train.py',
        'evaluate.py',
        'predict.py',
        'utils.py',
        'test_cnn.py',
        'train_complete.py',
        'install_deps.py',
        'README.md',
        'requirements_cnn.txt',
        'PLANNING_REPORT.md'
    ]
    
    all_exist = True
    all_syntax_ok = True
    
    for fname in required_files:
        fpath = os.path.join(base_dir, fname)
        exists = check_file_exists(fpath)
        all_exist = all_exist and exists
        
        if exists and fname.endswith('.py'):
            syntax_ok = check_syntax(fpath)
            all_syntax_ok = all_syntax_ok and syntax_ok
    
    print("\n" + "=" * 70)
    print("  VERIFICATION SUMMARY")
    print("=" * 70)
    print(f"  All files present: {'[OK]' if all_exist else '[MISSING]'}")
    print(f"  All syntax valid:  {'[OK]' if all_syntax_ok else '[ERROR]'}")
    
    # Count lines of code
    total_lines = 0
    for fname in required_files:
        if fname.endswith('.py'):
            fpath = os.path.join(base_dir, fname)
            with open(fpath, 'r', encoding='utf-8') as f:
                total_lines += len(f.readlines())
    
    print(f"  Total Python LOC:  {total_lines:,}")
    print(f"  Total files:       {len(required_files)}")
    
    print("\n" + "=" * 70)
    print("  BUILD STATUS: ", end="")
    if all_exist and all_syntax_ok:
        print("[SUCCESS] Ready for dependency installation")
    else:
        print("[INCOMPLETE] Check missing files above")
    print("=" * 70)
    
    print("\nNext steps:")
    print("  1. Install dependencies: python install_deps.py")
    print("  2. Run quick test:      python test_cnn.py")
    print("  3. Train model:         python train_complete.py")
    print("  4. Evaluate:            python evaluate.py")
    
    return 0 if (all_exist and all_syntax_ok) else 1

if __name__ == "__main__":
    sys.exit(main())
