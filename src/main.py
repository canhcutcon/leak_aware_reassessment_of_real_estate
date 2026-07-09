import pandas as pd
from pathlib import Path
from data_processor.data_merger import DataMerger
from data_processor.data_validator import DataValidator
from data_processor.property_data_processor import PropertyDataProcessor
from utils.logger import setup_logger
import os

def get_transaction_file_paths(base_dir="src/storage/data"):
    """
    Recursively search for files named 'transaction.xlsx' in base_dir.

    Args:
        base_dir (str): The root directory to search in.

    Returns:
        List[str]: A list of full file paths matching 'transaction.xlsx'.
    """
    transaction_files = [];
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.lower() in ["transaction.xlsx", "transactions.csv"]:
                transaction_files.append(os.path.join(root, file))
    return transaction_files

def main():
    # Setup logger
    global logger
    logger = setup_logger("data_processor")
    logger.info("Starting property data processing pipeline")

    try:
        # Initialize components
        data_merger = DataMerger(output_path="src")
        data_validator = DataValidator()
        property_processor = PropertyDataProcessor()

        # Get transaction file paths
        transaction_files = get_transaction_file_paths()
        logger.info(f"Found {len(transaction_files)} transaction files")
        
        # Process transaction data
        combined_transactions = property_processor.process_transaction_files(transaction_files)
        
        if combined_transactions.empty:
            logger.error("No transaction data was processed")
            return

        # Create a snapshot
        snapshot_data = property_processor.create_snapshot(
            combined_transactions, 
            f"snapshot_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
        )

        # Check data quality
        quality_metrics = data_validator.check_data_quality(combined_transactions)
        logger.info(f"Data quality metrics: {quality_metrics}")

        # Save processed data
        data_merger.save_training_data(combined_transactions, "property_transactions.csv")
        data_merger.save_training_data(snapshot_data, "property_transactions_snapshot.csv")
        
        logger.info("Property data processing completed successfully")
        logger.info(f"Processed {len(combined_transactions)} records from {len(transaction_files)} files")

    except Exception as e:
        logger.error(f"Error in data processing pipeline: {str(e)}")
        raise

if __name__ == "__main__":
    main() 