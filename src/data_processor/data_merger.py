from typing import Dict, List, Optional
import pandas as pd
from pathlib import Path
import logging
from abc import ABC, abstractmethod

class DataMerger(ABC):
    def __init__(self, output_path: str):
        self.output_path = Path(output_path)
        self.logger = logging.getLogger(__name__)

    def merge_data_sources(
        self,
        transaction_data: pd.DataFrame,
        commission_data: pd.DataFrame,
        invoice_data: pd.DataFrame,
        receipt_data: pd.DataFrame,
        merge_columns: Dict[str, List[str]]
    ) -> pd.DataFrame:
        """
        Merge multiple data sources into a single training dataset.
        
        Args:
            transaction_data: DataFrame containing transaction data
            commission_data: DataFrame containing commission data
            invoice_data: DataFrame containing invoice data
            receipt_data: DataFrame containing receipt data
            merge_columns: Dictionary mapping source names to their merge columns
            
        Returns:
            Merged DataFrame
        """
        try:
            # Start with transaction data as base
            merged_df = transaction_data.copy()
            
            # Merge commission data
            if not commission_data.empty:
                merged_df = self._merge_dataframe(
                    merged_df,
                    commission_data,
                    merge_columns.get('commission', [])
                )
            
            # Merge invoice data
            if not invoice_data.empty:
                merged_df = self._merge_dataframe(
                    merged_df,
                    invoice_data,
                    merge_columns.get('invoice', [])
                )
            
            # Merge receipt data
            if not receipt_data.empty:
                merged_df = self._merge_dataframe(
                    merged_df,
                    receipt_data,
                    merge_columns.get('receipt', [])
                )
            
            return merged_df
            
        except Exception as e:
            self.logger.error(f"Error merging data sources: {str(e)}")
            raise

    def _merge_dataframe(
        self,
        base_df: pd.DataFrame,
        merge_df: pd.DataFrame,
        merge_columns: List[str]
    ) -> pd.DataFrame:
        """
        Merge a single dataframe with the base dataframe.
        
        Args:
            base_df: Base DataFrame to merge into
            merge_df: DataFrame to merge from
            merge_columns: List of columns to use for merging
            
        Returns:
            Merged DataFrame
        """
        if not merge_columns:
            self.logger.warning("No merge columns specified, skipping merge")
            return base_df
            
        try:
            return pd.merge(
                base_df,
                merge_df,
                on=merge_columns,
                how='left',
                suffixes=('', '_duplicate')
            )
        except Exception as e:
            self.logger.error(f"Error merging dataframe: {str(e)}")
            raise

    def save_training_data(self, data: pd.DataFrame, filename: str = "training_data.csv"):
        """
        Save the merged data to a CSV file.
        
        Args:
            data: DataFrame to save
            filename: Name of the output file
        """
        try:
            output_file = self.output_path / filename
            data.to_csv(output_file, index=False)
            self.logger.info(f"Training data saved to {output_file}")
        except Exception as e:
            self.logger.error(f"Error saving training data: {str(e)}")
            raise 