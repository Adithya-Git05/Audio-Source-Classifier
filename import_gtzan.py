"""
Manual GTZAN Import Helper
If you've downloaded GTZAN manually, use this to import and organize it.
"""

import shutil
from pathlib import Path

def manual_import_gtzan():
    """Help user manually import downloaded GTZAN dataset."""
    
    project_root = Path(__file__).parent
    dataset_dir = project_root / "dataset"
    
    print("=" * 80)
    print("MANUAL GTZAN IMPORT")
    print("=" * 80)
    print(f"""
DOWNLOAD STEPS:
1. Visit: https://zenodo.org/record/165995
   (Or: https://github.com/mdeff/fsdnoises/releases)

2. Download: genres.tar.gz (~1.3 GB)

3. Extract the .tar.gz file using your system's archive utility
   (7-Zip, WinRAR, or Windows 11 native support)

4. You'll get a folder structure like:
   genres/
   ├── blues/
   ├── classical/
   ├── country/
   ├── disco/
   ├── hiphop/
   ├── jazz/
   ├── metal/
   ├── pop/
   ├── reggae/
   └── rock/

5. Copy ALL 10 genre folders to:
   {dataset_dir}/

6. Run: python import_gtzan.py

CURRENT STATUS:
""")
    
    # Check what's in dataset folder
    if dataset_dir.exists():
        genres_with_files = []
        empty_genres = []
        
        for genre_dir in sorted(dataset_dir.iterdir()):
            if genre_dir.is_dir():
                wav_files = list(genre_dir.glob("*.wav"))
                if len(wav_files) > 0:
                    genres_with_files.append((genre_dir.name, len(wav_files)))
                else:
                    empty_genres.append(genre_dir.name)
        
        if genres_with_files:
            print("✓ Genres with audio files:")
            for genre, count in genres_with_files:
                print(f"  - {genre}: {count} files")
            print(f"\nTotal files found: {sum(c for _, c in genres_with_files)}")
        else:
            print("⚠️  No audio files found yet.")
            print("\nPlease download and extract GTZAN, then copy the genre folders to:")
            print(f"  {dataset_dir}/")
        
        if empty_genres:
            print(f"\n⚠️  Empty genre folders: {', '.join(empty_genres)}")
    else:
        print("✗ dataset/ folder not found!")


def cleanup_project():
    """Remove unwanted files and folders."""
    
    project_root = Path(__file__).parent
    
    print("\n" + "=" * 80)
    print("CLEANUP: REMOVING UNWANTED FILES")
    print("=" * 80)
    
    # Directories to remove
    unwanted_dirs = [
        "dataset_temp_gtzan",
        "dataset_freesound_soundbible_backup",
        "dataset_synthetic_backup",
        "dataset_gtzan",
    ]
    
    # Remove old backup files from project (but not dataset itself)
    for dir_name in unwanted_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"Removing: {dir_name}/")
            shutil.rmtree(dir_path)
            print(f"  ✓ Deleted")
    
    # Files to remove
    unwanted_files = [
        "setup_gtzan.py",
        "generate_test_data.py",
    ]
    
    for file_name in unwanted_files:
        file_path = project_root / file_name
        if file_path.exists():
            print(f"Removing: {file_name}")
            file_path.unlink()
            print(f"  ✓ Deleted")
    
    print("\n✓ Cleanup complete!")


if __name__ == "__main__":
    manual_import_gtzan()
    cleanup_project()
    
    print("\n" + "=" * 80)
    print("NEXT STEPS")
    print("=" * 80)
    print("""
Once you've copied the GTZAN genre folders to dataset/, run:

  python main.py          # Train Random Forest on GTZAN
  python train_cnn.py     # Train CNN on GTZAN  
  python compare_models.py # Compare both models
""")
