import pandas as pd
import numpy as np

def match_listing(row, listing_df, listing_fields):
    print(row)
    project = row["Project Name"]
    transaction_price = row["Transaction Price"]
    target_postal = str(row.get("Postal Code", "")).strip()
    target_floor = row.get("Floor", None)
    target_unit = str(row.get("Unit Number", "")).strip()

    # Lọc danh sách theo project name
    candidates = listing_df[listing_df["projectName"] == project].copy()

    if candidates.empty:
        return pd.Series([None] * len(listing_fields), index=listing_fields)

    # Ưu tiên lọc theo Postal Code nếu có
    if target_postal and target_postal != 'nan':
        if "postalCode" in candidates.columns:
            postal_series = pd.Series(candidates["postalCode"]).astype(str).str.strip()
            candidates = candidates[postal_series == target_postal]

    if len(candidates) == 0:
        return pd.Series([None] * len(listing_fields), index=listing_fields)

    # Nếu có floor trong cả 2, tính khoảng cách
    if target_floor and target_floor != 'nan' and "floor" in candidates.columns:
        try:
            target_floor = int(target_floor)
            candidates["floorDiff"] = (candidates["floor"] - target_floor).abs()
        except:
            candidates["floorDiff"] = 1000
    else:
        candidates["floorDiff"] = 1000  # neutral high value

    # Ước lượng giá listing
    candidates["estimated_price"] = candidates["psf"] * candidates["floorArea"]
    candidates["diff"] = (candidates["estimated_price"] - transaction_price).abs()

    # Tổng score
    candidates["score"] = candidates["diff"] + candidates["floorDiff"] * 100  # trọng số ưu tiên floor

    # Lấy bản ghi tốt nhất
    best_match = candidates.sort_values("score").iloc[0]

    return best_match[listing_fields]

def main():
    # Load dữ liệu
    rent_df = pd.read_csv("src/storage/predict/transactions_rent_df.csv")
    listing_df = pd.read_csv("src/storage/data/rent_df.csv")

    # Chuẩn hóa project name
    rent_df["Project Name"] = rent_df["Project Name"].str.strip().str.upper()
    listing_df["projectName"] = listing_df["projectName"].str.strip().str.upper()

    # Các cột cần map từ listing
    listing_fields = ["bedrooms", "bathrooms", "floorArea", "psf", "district", "region", "intentType", "tenure"]

    # Apply từng dòng
    mapped_values = rent_df.apply(lambda row: match_listing(row, listing_df, listing_fields), axis=1)

    # Gộp lại
    rent_with_listing = pd.concat([rent_df, mapped_values], axis=1)

    # Xuất ra CSV
    rent_with_listing.to_csv("rent_transactions_enriched.csv", index=False)
    print("✅ Done. File saved to rent_transactions_enriched.csv")

if __name__ == "__main__":
    main()
