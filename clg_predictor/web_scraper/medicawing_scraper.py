import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
import time

# Use the same headers and helper function
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

def clean_rank(rank_text):
    """Cleans rank text and converts it to an integer."""
    if not isinstance(rank_text, str):
        return None
    numbers = re.findall(r'\d+', rank_text)
    return int(numbers[0]) if numbers else None

def scrape_medicawing_data():
    """Scrapes NEET cutoff data from medicawing.com."""
    # --- Step 1: Find the exact URL with the data table ---
    url = "https://medicawing.com/neet-cutoff/" # Placeholder URL
    print(f"-> Running Medicawing scraper on: {url}")
    
    # Add a delay to be respectful to the server
    time.sleep(2)

    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"   - Error fetching URL: {e}")
        return None

    soup = BeautifulSoup(response.content, 'html.parser')
    
    # --- Step 2: Find the correct CSS selector for the table ---
    # Use "Inspect" to find the table's tag and class/id (e.g., 'tablepress-123').
    data_table = soup.find('table', {'id': 'tablepress-cutoff-data'}) # Placeholder selector
    
    if not data_table or not data_table.find('tbody'):
        print("   - Could not find the data table on Medicawing. Please check the CSS selectors.")
        return None
        
    scraped_records = []
    
    # --- Step 3: Adapt the loop based on the table's column order ---
    for row in data_table.find('tbody').find_all('tr'):
        cells = row.find_all('td')
        
        # This structure assumes a specific order of columns. You must verify and adapt it.
        # Example Order: [College Name, Type, Domicile, Category, Min Rank, Max Rank]
        if len(cells) >= 6:
            try:
                college_name = cells[0].get_text(strip=True)
                college_type = cells[1].get_text(strip=True)
                domicile_state = cells[2].get_text(strip=True)
                category = cells[3].get_text(strip=True)
                min_rank = clean_rank(cells[4].get_text(strip=True))
                max_rank = clean_rank(cells[5].get_text(strip=True))
                
                if college_name and category and min_rank and max_rank:
                    scraped_records.append({
                        'college_name': college_name,
                        'type': college_type,
                        'category': category,
                        'min_rank': min_rank,
                        'max_rank': max_rank,
                        'domicile_state': domicile_state,
                        'year': 2025
                    })
            except (IndexError, ValueError):
                # Skip rows that don't have enough columns or have bad data
                continue
                
    if not scraped_records:
        print("   - No records were extracted. The table structure or column order may have changed.")
        return None

    print(f"-> Medicawing scraper finished. Found {len(scraped_records)} records.")
    return pd.DataFrame(scraped_records)