import pandas as pd
import json
import os
import time

# --- Step 1: Import your individual scraper functions from the correct files ---
# Ensure the function names inside your files match what you're importing here.
from web_scraper.medicawing_scraper import scrape_medicawing_data 
from web_scraper.mbbscoun import scrape_mbbscoun_data              

# --- Define the output path robustly ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(BASE_DIR, 'neet_cutoffs_dataset.json')

def clean_and_standardize(df):
    """
    Cleans, renames, and standardizes the combined DataFrame.
    """
    print("🧹 Cleaning and standardizing data...")
    
    rename_map = {
        'category': 'caste',
        'max_rank': 'cutoff_max_rank',
        'min_rank': 'cutoff_min_rank'
    }
    df.rename(columns=rename_map, inplace=True)
    
    required_cols = [
        'college_name', 'type', 'caste', 
        'cutoff_min_rank', 'cutoff_max_rank', 
        'domicile_state', 'year'
    ]
    for col in required_cols:
        if col not in df.columns:
            df[col] = None
            
    df['domicile_state'].fillna('All India', inplace=True)
    df['college_name'] = df['college_name'].str.strip().str.title()
    df['caste'] = df['caste'].str.strip().str.upper()
    
    initial_rows = len(df)
    df.dropna(subset=['cutoff_min_rank', 'cutoff_max_rank'], inplace=True)
    
    df['cutoff_min_rank'] = df['cutoff_min_rank'].astype(int)
    df['cutoff_max_rank'] = df['cutoff_max_rank'].astype(int)
    
    df.drop_duplicates(
        subset=['college_name', 'caste', 'cutoff_max_rank', 'year', 'domicile_state'], 
        inplace=True
    )
    final_rows = len(df)
    print(f"   - Removed {initial_rows - final_rows} duplicate or invalid rows.")
    
    return df

def main():
    """Main function to run all scrapers and process the data."""
    print("🚀 Starting the master scraping process...")
    start_time = time.time()
    
    # --- Run all individual scrapers ---
    medicawing_df = scrape_medicawing_data()  # <-- CHANGED
    mbbscoun_df = scrape_mbbscoun_data()      # <-- CHANGED
    
    # --- Combine data from all sources ---
    all_dataframes = [df for df in [medicawing_df, mbbscoun_df] if df is not None and not df.empty] # <-- CHANGED
    
    if not all_dataframes:
        print("❌ Scraping failed. No data was gathered.")
        return

    combined_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"\n✅ Combined {len(combined_df)} records from all sources.")

    # --- Clean, standardize, and de-duplicate the final dataset ---
    final_df = clean_and_standardize(combined_df)

    # --- Save the final, clean data to JSON ---
    result = final_df.to_dict('records')
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=4, ensure_ascii=False)
    
    end_time = time.time()
    print(f"\n✨ Scraping complete! Final dataset with {len(final_df)} records saved to {OUTPUT_FILE}")
    print(f"   - Total time taken: {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    main()