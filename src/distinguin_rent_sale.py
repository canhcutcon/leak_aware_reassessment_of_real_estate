import pandas as pd

def parse_date_safe(date_str):
    try:
        return pd.to_datetime(date_str, errors='coerce').strftime("%Y-%m-%d")
    except:
        return None




def main():
    # cases = pd.read_csv('src/storage/data/property_cases_enriched.csv')
    # transactions = pd.read_csv('src/storage/data/property_transactions_enriched.csv')

    # for col in ["Transaction Date", "Submission Date", "Resubmission Date"]:
    #     print(col)
    #     if col in transactions.columns:
    #         transactions[col] = transactions[col].apply(parse_date_safe)
    #     if col in cases.columns:
    #         cases[col] = cases[col].apply(parse_date_safe)
    
    # df_merged = pd.concat([cases, transactions], ignore_index=True)

    # df_merged.to_csv("src/storage/data/property_cases_transactions_enriched.csv", index=False)
    # print(df_merged.head())
    transactions = pd.read_csv('src/storage/data/property_cases_transactions_enriched.csv')
    rent = []
    sale = []

    for index, row in transactions.iterrows():
        print(row['Sale/Rental Type'])
        if row['Sale/Rental Type'] == 'Sale' or row['Sale/Rental Type'] == 'Resale':
            sale.append(row)
        else:
            rent.append(row)

    rent = pd.DataFrame(rent)
    sale = pd.DataFrame(sale)
    rent.to_csv('src/storage/predict/transactions_rent_df.csv', index=False)
    sale.to_csv('src/storage/predict/transactions_sale_df.csv', index=False)
    print(rent.head())
    print(sale.head())


if __name__ == "__main__":
    main()