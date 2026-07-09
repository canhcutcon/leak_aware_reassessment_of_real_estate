import pandas as pd
from time import sleep
import os
import requests

def search_onemap(search_val):
    url = "https://api.redoc.co/one-map"
    params = {
        "searchVal": search_val,
        "returnGeom": "N",
        "getAddrDetails": "Y"
    }
    response = requests.get(url, params=params)
    data = response.json()
    return data

def fetch_project_name_from_onemap(postal_code: str) -> str:
    """Gọi OneMap.sg API để lấy tên dự án (BUILDING) từ Postal Code"""
    try:
        # url = "https://developers.onemap.sg/commonapi/search"
        url = "https://www.onemap.gov.sg/api/common/elastic/search?returnGeom=Y&getAddrDetails=Y&pageNum=1"
        accessToken = os.environ["ONEMAP_ACCESS_TOKEN"]
        params = {
            "searchVal": postal_code,
            "returnGeom": "Y",
            "getAddrDetails": "Y",
            "pageNum": 1
        }

        headers = {
            "Authorization": f"{accessToken}"
        }
        response = requests.get(url, params=params, timeout=10, headers=headers)
        data = response.json()
        if data.get("found", 0) > 0:
            return data["results"][0].get("BUILDING", "")
        else:
            return ""
    except Exception as e:
        print(f"Lỗi khi fetch postal code {postal_code}: {e}")
        return ""

def main():
    # Đọc file dữ liệu gốc
    # file_path = "src/storage/property_transactions.csv"
    file_path = "src/storage/data/case.xlsx"
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    elif file_path.endswith(".xlsx"):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format")
    
    df_enriched = df.copy()

    # Lấy danh sách mã bưu chính duy nhất
    postal_codes = df_enriched["Postal Code"].dropna().astype(str).unique()
    print(f"🔍 Tổng cộng {len(postal_codes)} mã postal cần tra cứu")

    # Khởi tạo dict lưu mapping postal → project
    postal_code_to_project = {}

    # Tra project name cho từng postal code
    for code in postal_codes:
        if code not in postal_code_to_project:
            project_name = fetch_project_name_from_onemap(code)
            # project_name = search_onemap(code)
            print(f"{code} → {project_name}")
            postal_code_to_project[code] = project_name
            sleep(0.5)  # Tránh rate limit của OneMap
    # Mapping vào DataFrame
    df_enriched["Project Name"] = df_enriched["Postal Code"].astype(str).apply(lambda x: postal_code_to_project.get(x, ""))

    # Xuất ra file enrich
    output_path = "src/storage/data/property_cases_enriched.csv"
    df_enriched.to_csv(output_path, index=False)
    print(f"✅ Done! File enriched saved to: {output_path}")

if __name__ == "__main__":
    main()






