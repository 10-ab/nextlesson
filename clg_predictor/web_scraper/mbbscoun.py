import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time

# Set a User-Agent to mimic a real browser visit
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

def clean_rank(rank_text):
    """Cleans rank text and converts it to an integer."""
    if not isinstance(rank_text, str):
        return None
    numbers = re.findall(r'\d+', rank_text)
    return int(numbers[0]) if numbers else None

def scrape_mbbscoun_data():
    """Scrapes NEET cutoff data from mbbscoun.com."""
    # --- Step 1: Find the exact URL with the data table ---
    # This URL is a placeholder. You must find the correct one.
    url = "https://www.mbbscouncil.com/neet-pg-counselling-colleges-cutoff/"
    print(f"-> Running MBBSCouncil scraper on: {url}")
    
    # Add a delay to be respectful to the server
    time.sleep(2)

    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"   - Error fetching URL: {e}")
        return None

    soup = BeautifulSoup(response.content, 'html.parser')
    
    # --- Step 2: Find the correct CSS selector for the main data container ---
    # Use your browser's "Inspect" tool. This will likely be a <div> with a unique id or class.
    data_container = soup.find('div', {'id': 'table-wrapper-id'}) # Placeholder selector
    
    if not data_container:
        print("   - Could not find the data container on MBBSCouncil. Please check the CSS selectors.")
        return None
        
    scraped_records = []
    
    # --- Step 3: Find the selector for each row and adapt the loop ---
    # Each college's data might be in a 'div' with a class like 'data-row'.
    for row in data_container.find_all('div', {'class': 'college-data-row'}): # Placeholder selector
        try:
            # You must find the specific class for each piece of data within the row.
            college_name = row.find('h3', {'class': 'college-name'}).get_text(strip=True)
            college_type = row.find('span', {'class': 'college-type-info'}).get_text(strip=True)
            category = row.find('span', {'class': 'category-tag'}).get_text(strip=True)
            min_rank = clean_rank(row.find('div', {'class': 'opening-rank'}).get_text(strip=True))
            max_rank = clean_rank(row.find('div', {'class': 'closing-rank'}).get_text(strip=True))
            domicile_state = row.find('span', {'class': 'domicile-state-info'}).get_text(strip=True)

            if college_name and category and min_rank and max_rank:
                scraped_records.append({
                    'college_name': college_name,
                    'type': college_type,
                    'category': category,
                    'min_rank': min_rank,
                    'max_rank': max_rank,
                    'domicile_state': domicile_state,
                    'year': 2025 # You can make this dynamic
                })
        except (AttributeError, IndexError):
            # This handles cases where a row might be structured differently (e.g., an ad)
            continue
            
    if not scraped_records:
        print("   - No records were extracted. The site structure may have changed.")
        return None
        
    print(f"-> MBBSCouncil scraper finished. Found {len(scraped_records)} records.")
    return pd.DataFrame(scraped_records)