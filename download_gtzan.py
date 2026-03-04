"""
Complete GTZAN Download and Setup
- Downloads GTZAN dataset
- Extracts and organizes files
- Cleans up all unwanted files and backups
- Validates the final structure
"""

import os
import sys
import tarfile
import urllib.request
from pathlib import Path
import shutil

def download_gtzan_dataset():
    """Download GTZAN from reliable mirrors."""
    
    project_root = Path(__file__).parent
    dataset_dir = project_root / "dataset_temp_gtzan"
    
    print("=" * 80)
    print("GTZAN DATASET DOWNLOAD")
    print("=" * 80)
    
    dataset_dir.mkdir(exist_ok=True)
    archive_path = dataset_dir / "genres.tar.gz"
    
    # Try multiple mirrors
    mirrors = [
        ("Zenodo", "https://zenodo.org/record/165995/files/genres.tar.gz"),
        ("GitHub Release", "https://github.com/mdeff/fsdnoises/releases/download/v1.0/genres.tar.gz"),
    ]
    
    for mirror_name, url in mirrors:
        print(f"\n[Attempt] {mirror_name}")
        print(f"URL: {url}")
        try:
            print("Downloading (this will take 5-10 minutes, ~1.3 GB)...")
            urllib.request.urlretrieve(
                url, 
                archive_path,
                reporthook=lambda block, size, total: print(
                    f"\r  Downloaded: {min(100, (block * size * 100 / total)):.1f}%", 
                    end=""
                )
            )
            print("\n✓ Download successful!")
            return archive_path
        except Exception as e:
            print(f"\n✗ Download failed: {e}")
            if archive_path.exists():
                archive_path.unlink()
            continue
    
    print("\n" + "=" * 80)
    print("⚠️  AUTOMATIC DOWNLOAD FAILED")
    print("=" * 80)
    print("""
Please download GTZAN manually:

Option 1: Zenodo (Recommended)
  URL: https://zenodo.org/record/165995
  Click "Download" button for "genres.tar.gz"

Option 2: GitHub
  URL: https://github.com/mdeff/fsdnoises/releases
  Download "genres.tar.gz" from latest release

AFTER DOWNLOADING:
1. Extract the .tar.gz file
2. You'll get a "genres" folder with 10 subfolders (blues, classical, etc.)
3. Copy all 10 genre folders to: dataset/
4. Run: python download_gtzan.py (to extract and organize)
""")
    return None


def extract_and_organize(archive_path):
    """Extract GTZAN archive and organize into genre folders."""
    
    project_root = Path(__file__).parent
    temp_dir = project_root / "dataset_temp_gtzan"
    dataset_dir = project_root / "dataset"
    
    print("\n" + "=" * 80)
    print("EXTRACTING AND ORGANIZING")
    print("=" * 80)
    
    # Extract archive
    print("\nExtracting archive (this may take a few minutes)...")
    try:
        with tarfile.open(archive_path, 'r:gz') as tar:
            tar.extractall(temp_dir)
        print("✓ Extraction complete!")
    except Exception as e:
        print(f"✗ Extraction failed: {e}")
        return False
    
    # Find genres folder
    genres_source = None
    for candidate in temp_dir.rglob("genres"):
        if candidate.is_dir() and len(list(candidate.glob("*"))) > 0:
            genres_source = candidate
            break
    
    if not genres_source:
        print("✗ Could not find 'genres' folder in extracted files")
        return False
    
    print(f"\nFound extracted genres folder: {genres_source}")
    
    # Organize into dataset
    print("\nOrganizing into genre folders...")
    
    genre_folders = sorted([d for d in genres_source.iterdir() if d.is_dir()])
    print(f"Found {len(genre_folders)} genres")
    
    for genre_folder in genre_folders:
        genre_name = genre_folder.name
        target_dir = dataset_dir / genre_name
        
        # Get wav files
        wav_files = list(genre_folder.glob("*.wav"))
        print(f"  {genre_name:12s}: {len(wav_files):3d} files → {target_dir}")
        
        # Remove old folder if exists
        if target_dir.exists():
            shutil.rmtree(target_dir)
        
        # Copy new files
        shutil.copytree(genre_folder, target_dir)
    
    return True


def cleanup_unwanted_files():
    """Remove all unwanted files and directories."""
    
    project_root = Path(__file__).parent
    
    print("\n" + "=" * 80)
    print("CLEANUP: REMOVING UNWANTED FILES")
    print("=" * 80)
    
    # Directories to remove
    unwanted_dirs = [
        "dataset_temp_gtzan",
        "dataset_freesound_soundbible_backup",
        "dataset_synthetic_backup",
        "__pycache__",
        ".pytest_cache",
    ]
    
    for dir_name in unwanted_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"Removing: {dir_name}/")
            shutil.rmtree(dir_path)
            print(f"  ✓ Deleted")
    
    # Files to remove (keep only essential ones)
    unwanted_files = [
        "download_gtzan.py",
        "setup_gtzan.py",
        "generate_test_data.py",
    ]
    
    for file_name in unwanted_files:
        file_path = project_root / file_name
        if file_path.exists():
            print(f"Removing: {file_name}")
            file_path.unlink()
            print(f"  ✓ Deleted")
    
    # Clean pycache recursively
    for pycache in project_root.rglob("__pycache__"):
        shutil.rmtree(pycache)
    
    # Remove .pyc files
    for pyc in project_root.rglob("*.pyc"):
        pyc.unlink()
    
    print("✓ Cleanup complete!")


def validate_gtzan():
    """Validate GTZAN dataset is properly set up."""
    
    project_root = Path(__file__).parent
    dataset_dir = project_root / "dataset"
    
    print("\n" + "=" * 80)
    print("VALIDATION: GTZAN DATASET")
    print("=" * 80)
    
    if not dataset_dir.exists():
        print("✗ dataset/ folder not found!")
        return False
    
    expected_genres = [
        'blues', 'classical', 'country', 'disco', 'hiphop',
        'jazz', 'metal', 'pop', 'reggae', 'rock'
    ]
    
    total_files = 0
    missing_genres = []
    
    for genre in expected_genres:
        genre_dir = dataset_dir / genre
        if genre_dir.exists():
            wav_files = list(genre_dir.glob("*.wav"))
            num_files = len(wav_files)
            total_files += num_files
            status = "✓" if num_files > 0 else "⚠"
            print(f"  {status} {genre:12s}: {num_files:4d} files")
            if num_files == 0:
                missing_genres.append(genre)
        else:
            print(f"  ✗ {genre:12s}: FOLDER NOT FOUND")
            missing_genres.append(genre)
    
    print(f"\nTotal files: {total_files}")
    print(f"Genres: {len(expected_genres) - len(missing_genres)}/10")
    
    if total_files == 0:
        print("\n✗ No GTZAN files found!")
        return False
    elif missing_genres:
        print(f"\n⚠️  Missing genres: {', '.join(missing_genres)}")
        return False
    else:
        print("\n✓ GTZAN dataset validation PASSED!")
        return True


def main():
    """Complete GTZAN download and setup."""
    
    project_root = Path(__file__).parent
    
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 15 + "GTZAN GENRE DATASET - COMPLETE SETUP" + " " * 27 + "║")
    print("╚" + "═" * 78 + "╝")
    
    # Step 1: Download
    archive_path = download_gtzan_dataset()
    if not archive_path:
        print("\n❌ Setup incomplete - download GTZAN manually and try again")
        return False
    
    # Step 2: Extract and Organize
    if not extract_and_organize(archive_path):
        print("\n❌ Extraction failed")
        return False
    
    # Step 3: Cleanup
    cleanup_unwanted_files()
    
    # Step 4: Validate
    if not validate_gtzan():
        print("\n⚠️  Validation issues detected")
        return False
    
    # Success!
    print("\n" + "=" * 80)
    print("✅ GTZAN SETUP COMPLETE!")
    print("=" * 80)
    print(f"""
Dataset location: {project_root / 'dataset'}

NEXT STEPS - Run the pipelines:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Train Random Forest on GTZAN:
   python main.py

2. Train CNN on GTZAN:
   python train_cnn.py

3. Compare both models:
   python compare_models.py

All unwanted files and backups have been removed. 
Your project is now clean and ready for GTZAN training!
""")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
