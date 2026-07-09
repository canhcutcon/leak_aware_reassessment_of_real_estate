import requests
import pandas as pd
import json
from time import sleep
from bs4 import BeautifulSoup
from typing import Callable
import pandas as pd
from time import sleep
from random import randint
import time

# Tạo session giả lập trình duyệt
session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/137.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9,vi;q=0.8",
    "Referer": "https://www.propertyguru.com.sg/",
    "Origin": "https://www.propertyguru.com.sg",
})

# Warm up để lấy cookie Cloudflare
def warm_up():
    session.get("https://www.propertyguru.com.sg")
    sleep(1)

# Hàm chính lấy dữ liệu property theo tên
def fetch_property_data_for_sale(query: str) -> pd.DataFrame:
    if not session.cookies.get("__cf_bm"):
        warm_up()

    url = f"https://www.propertyguru.com.sg/property-for-sale?freetext={query.replace(' ', '+')}&isCommercial=false"
    response = session.get(url)
    soup = BeautifulSoup(response.text, "html.parser")

    script_tag = soup.find("script", id="__NEXT_DATA__")
    if not script_tag:
        print(f"❌ JSON not found in HTML for {query}")
        return pd.DataFrame()

    # Get the text content from script tag safely
    script_content = getattr(script_tag, 'string', None)
    if not script_content:
        print(f"❌ Script content is empty for {query}")
        return pd.DataFrame()

    data = json.loads(script_content)

    try:
        listings = data.get("props", {}).get("pageProps", {}).get("pageData", {}).get("data", {}).get("listingsData")
        if not listings:
            print(f"❌ listingsData not found for {query}")
            return pd.DataFrame()
    except KeyError:
        print(f"❌ Không tìm thấy listingsData trong phản hồi for {query}")
        return pd.DataFrame()

    extracted = []
    for listing in listings:
        d = listing["listingData"]
        segment_meta = listing.get("segment", {}).get("parameters", {}).get("metaData", {}).get("listingData", {})
        agent = listing.get("segment", {}).get("parameters", {}).get("metaData", {}).get("agentData", {})

        item = {
            "listingId": d.get("id"),

            "title": d.get("localizedTitle"),
            "price": d.get("price", {}).get("value"),
            "bedrooms": d.get("bedrooms"),
            "bathrooms": d.get("bathrooms"),
            "floorArea": d.get("floorArea"),
            "psf": d.get("pricePerArea", {}).get("localeStringValue"),
            "district": d.get("additionalData", {}).get("districtText"),
            "region": d.get("additionalData", {}).get("regionText"),
            "tenure": d.get("additionalData", {}).get("tenure"),
            "propertyType": d.get("propertyType"),
            "projectId": d.get("projectId"),
            "url": d.get("url"),
            # Thông tin enrich từ segment
            "districtCode": segment_meta.get("district"),
            "districtName": segment_meta.get("districtName"),
            "regionCode": segment_meta.get("region"),
            "regionName": segment_meta.get("regionName"),
            "intentType": segment_meta.get("intentType"),
            "bedrooms_enrich": segment_meta.get("bedroom"),
            "bathrooms_enrich": segment_meta.get("bathroom"),
            "floorArea_enrich": segment_meta.get("floorArea"),
            "price_enrich": segment_meta.get("price"),
            "projectId_enrich": segment_meta.get("projectId"),
            "propertyType_enrich": segment_meta.get("propertyType"),
            "tenure_enrich": segment_meta.get("tenure"),
            "isVerified": segment_meta.get("isVerified"),
            "isProjectListing": segment_meta.get("isProjectListing"),
            "isPremiumListing": segment_meta.get("isPremiumListing"),
            "propertyTypeGroup": segment_meta.get("propertyTypeGroup"),
            "adProduct": segment_meta.get("adProduct"),
            "listingProduct": ",".join(segment_meta.get("listingProduct", [])),
        }
        extracted.append(item)

    return pd.DataFrame(extracted)

def fetch_property_data_for_rent(query: str) -> pd.DataFrame:
    if not session.cookies.get("__cf_bm"):
        warm_up()

    url = f"https://www.propertyguru.com.sg/property-for-rent?freetext={query.replace(' ', '+')}&isCommercial=false"
    response = session.get(url)
    soup = BeautifulSoup(response.text, "html.parser")

    script_tag = soup.find("script", id="__NEXT_DATA__")
    if not script_tag:
        print(f"❌ JSON not found in HTML for {query}")
        return pd.DataFrame()

    # Get the text content from script tag safely
    script_content = getattr(script_tag, 'string', None)
    if not script_content:
        print(f"❌ Script content is empty for {query}")
        return pd.DataFrame()

    data = json.loads(script_content)

    try:
        listings = data.get("props", {}).get("pageProps", {}).get("pageData", {}).get("data", {}).get("listingsData")
        if not listings:
            print(f"❌ listingsData not found for {query}")
            return pd.DataFrame()
    except KeyError:
        print(f"❌ Không tìm thấy listingsData trong phản hồi for {query}")
        return pd.DataFrame()

    extracted = []
    for listing in listings:
        d = listing["listingData"]
        segment_meta = listing.get("segment", {}).get("parameters", {}).get("metaData", {}).get("listingData", {})
        item = {
            "projectName": query,
            "title": d.get("localizedTitle"),
            "price": d.get("price", {}).get("value"),
            "bedrooms": d.get("bedrooms"),
            "bathrooms": d.get("bathrooms"),
            "floorArea": d.get("floorArea"),
            "psf": d.get("pricePerArea", {}).get("localeStringValue"),
            "district": d.get("additionalData", {}).get("districtText"),
            "districtCode": segment_meta.get("district"),
            "districtName": segment_meta.get("districtName"),
            "region": d.get("additionalData", {}).get("regionText"),
            "regionCode": segment_meta.get("region"),
            "regionName": segment_meta.get("regionName"),
            "intentType": segment_meta.get("intentType"),
            "tenure": d.get("additionalData", {}).get("tenure"),
            "propertyType": d.get("propertyType"),
            "projectId": d.get("projectId"),
            "url": d.get("url")
        }
        extracted.append(item)

    return pd.DataFrame(extracted)

def batch_fetch_projects(
    project_list: list,
    fetch_function: Callable[[str], pd.DataFrame],
    delay: float = 1.0,
    chunk_size: int = 20,
    output_path: str = "output.csv",
    fail_log_path: str = "failed_projects.txt",
    retry_times: int = 3,
    timeout: int = 10
) -> tuple[list[pd.DataFrame], list[str]]:
    all_results = []
    failed_projects = []

    for i in range(0, len(project_list), chunk_size):
        chunk = project_list[i:i + chunk_size]
        print(f"🔄 Processing chunk {i//chunk_size + 1}/{(len(project_list)-1)//chunk_size + 1}")
        for project in chunk:
            retries = 0
            while retries < retry_times:
                try:
                    print(f"→ Fetching: {project} (attempt {retries + 1})")
                    df = fetch_function(project)
                    if not df.empty:
                        all_results.append(df)
                    else:
                        failed_projects.append(project)
                    break  # success or empty, exit retry loop
                except (requests.exceptions.RequestException, Exception) as e:
                    print(f"⚠️ Error for {project}: {e}")
                    retries += 1
                    time.sleep(1)
            else:
                print(f"❌ Failed after {retry_times} retries: {project}")
                failed_projects.append(project)

            time.sleep(delay + randint(0, 200) / 1000.0)  # jitter

    if all_results:
        pd.concat(all_results).to_csv(output_path, index=False)
        print(f"✅ Saved fetched results to {output_path}")

    if failed_projects:
        with open(fail_log_path, "w") as f:
            f.write("\n".join(failed_projects))
        print(f"⚠️ Logged failed projects to {fail_log_path}")

    return all_results, failed_projects


if __name__ == "__main__":
    # Đọc input files
    cases = pd.read_csv("src/storage/data/property_cases_enriched.csv")
    transactions = pd.read_csv("src/storage/data/property_transactions_enriched.csv")

    project_names = pd.concat([cases["Project Name"], transactions["Project Name"]]) \
                      .dropna() \
                      .unique()
    project_names = [p.strip() for p in project_names if p.strip().upper() != "NIL"]

    # Gọi API & xuất file
    sale_results, sale_failed = batch_fetch_projects(
        project_list=project_names,
        fetch_function=fetch_property_data_for_sale,
        output_path="src/storage/data/sale_df.csv",
        fail_log_path="src/storage/data/sale_failed.txt"
    )

    rent_results, rent_failed = batch_fetch_projects(
        project_list=project_names,
        fetch_function=fetch_property_data_for_rent,
        output_path="src/storage/data/rent_df.csv",
        fail_log_path="src/storage/data/rent_failed.txt"
    )