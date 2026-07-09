import requests
import pandas as pd
import json
from time import sleep

# Khởi tạo session và đặt header mặc định giống Chrome
session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/137.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9,vi;q=0.8",
    "Referer": "https://www.propertyguru.com.sg/listing/for-sale-castle-green-25511951",
    "Origin": "https://www.propertyguru.com.sg",
})

# Tuỳ chọn: “warm up” để nhận cookie Cloudflare
def warm_up():
    session.get("https://www.propertyguru.com.sg")
    # có thể phải chờ một chút để cf_clearance tóc tự động set
    sleep(1)

def get_price_aggregation(
    property_id: int,
    bedrooms: list[str],
    session: requests.Session = session,
    **kwargs
) -> pd.DataFrame:
    url = "https://www.propertyguru.com.sg/api/consumer/listings/other"
    params = {
        "statusCode": "ACT",
        "listingType": "SALE",
        "listingTypeText": "For+Sale",
        "propertyName": "Castle+Green",
        "locale": "en",
        "region": "sg",
        "marketplace": "pg",
        "metadata[dataAutomationId]": "other-listing-widget"
    }

    if not session.cookies.get("__cf_bm"):
        warm_up()

    resp = session.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()

    # Trích ra list of dict
    items = data.get("items", [])
    print(items)
    # Flatten nested dicts vào các cột phẳng
    df = pd.json_normalize(items, sep="_")
    return df

# Tương tự cho lịch sử transactions
def get_transaction_history(
    property_id: int,
    bedrooms: list[str],
    session: requests.Session = session,
    **kwargs
) -> pd.DataFrame:
    url = "https://www.propertyguru.com.sg/api/consumer/property-transactions/transactions"
    params = {
        "isNew": str(kwargs.get("is_new", True)).lower(),
        "transactionType": kwargs.get("transaction_type", "sales"),
        "propertyTypeGroup": kwargs.get("property_type_group", "N"),
        "propertyTypeCode": kwargs.get("property_type_code", "CONDO"),
        "propertyId": property_id,
        "streetName": kwargs.get("street_name", "Yio Chu Kang Road"),
        "districtCode": kwargs.get("district_code", "D26"),
        "projectName": kwargs.get("project_name", "Castle Green"),
        "bedrooms": json.dumps(bedrooms),
        "locale": kwargs.get("locale", "en"),
        "region": kwargs.get("region", "sg"),
    }

    if not session.cookies.get("__cf_bm"):
        warm_up()

    resp = session.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()
    return pd.DataFrame(data.get("data", data))

if __name__ == "__main__":
    print(get_price_aggregation(200, ["3"]))
    # get_transaction_history(200, ["3"])
    

import pandas as pd
from typing import Dict, Any
import requests
from time import sleep

# Load transaction data from Excel
file_path = "/mnt/data/property_transactions.xlsx"
df = pd.read_excel(file_path)

# Simulated project slug mapping for test (real code should auto-generate or resolve slugs)
project_name_to_slug = {
    "CASTLE GREEN": "castle-green-200",
    "COLIWOO BALESTIER 320": "coliwoo-balestier-320"
}

# Define a function to query PropertyGuru API with project slug and extract features
def fetch_propertyguru_features(project_slug: str) -> list[Dict[str, Any]]:
    url = "https://www.propertyguru.com.sg/api/consumer/listings/other"
    params = {
        "projectUrl": project_slug,
        "statusCode": "ACT",
        "listingType": "SALE",
        "locale": "en",
        "region": "sg",
        "marketplace": "pg",
        "metadata[dataAutomationId]": "other-listing-widget"
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        return data.get("items", [])
    except Exception as e:
        print(f"❌ Error fetching from PropertyGuru for {project_slug}: {e}")
        return []

# Extract features from API response item
def extract_features_from_item(item: Dict[str, Any]) -> Dict[str, Any]:
    listing_data = item.get("context", {}).get("segmentData", {}).get("listingData", {})
    rooms = item.get("data", {}).get("rooms", {})
    
    return {
        "beds": int(rooms.get("beds", 0)) if rooms.get("beds") else None,
        "baths": int(rooms.get("baths", 0)) if rooms.get("baths") else None,
        "isStudioOrRoom": rooms.get("isStudioOrRoom"),
        "floorArea": listing_data.get("floorArea"),
        "district": listing_data.get("district"),
        "districtName": listing_data.get("districtName"),
        "region": listing_data.get("region"),
        "regionName": listing_data.get("regionName"),
        "intentType": listing_data.get("intentType"),
        "propertyType": listing_data.get("propertyType"),
        "propertyTypeGroup": listing_data.get("propertyTypeGroup"),
        "tenure": listing_data.get("tenure"),
        "isNewProject": listing_data.get("isNewProject"),
        "isVerified": listing_data.get("isVerified"),
        "isPremiumListing": listing_data.get("isPremiumListing"),
        "projectId": listing_data.get("projectId")
    }

# Iterate and enrich
enriched_rows = []
for idx, row in df.iterrows():
    project_name = str(row.get("Project Name", "")).strip().upper()
    slug = project_name_to_slug.get(project_name)
    if not slug:
        continue

    items = fetch_propertyguru_features(slug)
    if not items:
        continue

    features = extract_features_from_item(items[0])  # Only use first listing per project
    base = row.to_dict()
    base.update(features)
    enriched_rows.append(base)
    sleep(0.5)

# Convert to DataFrame and calculate additional features
df_enriched = pd.DataFrame(enriched_rows)
df_enriched["transactionYear"] = pd.to_datetime(df_enriched["Transaction Date"], errors='coerce').dt.year
df_enriched["transactionMonth"] = pd.to_datetime(df_enriched["Transaction Date"], errors='coerce').dt.month
df_enriched["quarter"] = pd.to_datetime(df_enriched["Transaction Date"], errors='coerce').dt.quarter
df_enriched["pricePerSqft"] = df_enriched["Transaction Price"] / df_enriched["floorArea"]

# Export to CSV
output_path = "/mnt/data/enriched_property_transactions.csv"
df_enriched.to_csv(output_path, index=False)

