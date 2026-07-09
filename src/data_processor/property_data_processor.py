from typing import List, Dict, Any, Optional
import pandas as pd
from pathlib import Path
import logging
from datetime import datetime
import numpy as np

class PropertyDataProcessor:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def process_transaction_files(self, file_paths: List[str]) -> pd.DataFrame:
        """
        Process multiple transaction Excel files and combine them.
        
        Args:
            file_paths: List of file paths to process
            
        Returns:
            Combined DataFrame with standardized columns
        """
        processed_dataframes = []
        
        for file_path in file_paths:
            try:
                if Path(file_path).exists():
                    df = self._process_single_file(file_path)
                    if df is not None and not df.empty:
                        processed_dataframes.append(df)
                        self.logger.info(f"Processed {file_path}: {len(df)} rows")
                else:
                    self.logger.warning(f"File not found: {file_path}")
                    
            except Exception as e:
                self.logger.error(f"Error processing {file_path}: {str(e)}")
        
        if processed_dataframes:
            combined_df = pd.concat(processed_dataframes, ignore_index=True)
            self.logger.info(f"Combined {len(combined_df)} total records from {len(processed_dataframes)} files")
            return combined_df
        else:
            self.logger.error("No data was successfully processed")
            return pd.DataFrame()

    def format_column_name(self, column_name: str) -> str:
        """
        Format column name to snake_case.
        """
        return column_name.lower().replace(' ', '_').replace('-', '_')

    def _process_single_file(self, file_path: str) -> Optional[pd.DataFrame]:
        """
        Process a single Excel file.
        
        Args:
            file_path: Path to the Excel file
            
        Returns:
            Processed DataFrame or None if processing fails
        """
        try:
            # Load Excel file
            df = pd.read_excel(file_path)
            
            # Extract agency information from path
            path_parts = Path(file_path).parts
            agency_name = self._extract_agency_name(path_parts)
            
            # Add metadata columns
            df['agency'] = agency_name
            df['source_file'] = file_path
            df['processed_date'] = datetime.now()
            
            # Standardize column names (convert to lowercase, replace spaces with underscores)
            # df.columns = [col for col in df.columns]
            df = pd.DataFrame({
                "Transaction No": df["Transaction No"],
                "Block": df.get("Address - Block", np.nan),
                "Floor": df.get("Floor", np.nan),
                "Unit Number": df.get("Address - Sub Premise", np.nan),
                "Postal Code": df.get("Address - Postal Code", np.nan),
                "Property Type": df.apply(self.determine_property_type, axis=1),
                "Transaction Date": df["Completion Date"].apply(self.format_vietnamese_date),
                "Represented": df["Representing"],
                "Registration Number":" ",
                "Sale/Rental Type": df["Transaction Type"],
                "Submission Date": df["Submit Time"].apply(self.format_vietnamese_date),
                "Resubmission Date": df["Submit Time"].apply(self.format_vietnamese_date),
                "Transaction Price": df["Price"],
                "Status": df["Status"],
                # "Builtup Area": df.get("Builtup Area", np.nan),
                # "Builtup Area - Unit": df.get("Builtup Area - Unit", np.nan),
                # "Closing Agent - License Number": df.get("Closing Agent - License Number", np.nan),
                # "Closing Agent - Agency": df.get("Closing Agent - Agency", np.nan),
                # "Closing Agent - Gross Commission": df.get("Closing Agent - Gross Commission", np.nan),
            })
            return df
            
        except Exception as e:
            self.logger.error(f"Error processing file {file_path}: {str(e)}")
            return None

    def _extract_agency_name(self, path_parts: tuple) -> str:
        """
        Extract agency name from file path.
        
        Args:
            path_parts: Tuple of path components
            
        Returns:
            Agency name
        """
        # Agency name is the parent directory of the transaction file
        # (src/storage/data/<agency>/transaction.xlsx)
        return path_parts[-2] if len(path_parts) > 1 else 'unknown'

    def add_audit_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add audit columns for tracking changes.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with audit columns
        """
        df['created_by'] = 'system'
        df['updated_by'] = 'system'
        df['version'] = 1
        return df

    def create_snapshot(self, df: pd.DataFrame, snapshot_name: str) -> pd.DataFrame:
        """
        Create a snapshot of the current data.
        
        Args:
            df: Input DataFrame
            snapshot_name: Name for the snapshot
            
        Returns:
            DataFrame with snapshot information
        """
        snapshot_df = df.copy()
        snapshot_df['snapshot_name'] = snapshot_name
        snapshot_df['snapshot_date'] = datetime.now()
        return snapshot_df 

    def format_vietnamese_date(self, date):
        if pd.isnull(date):
            return ""
        if isinstance(date, str):
            try:
                date = pd.to_datetime(date)
            except Exception:
                return ""
        return f"{date.day} thg {date.month} {date.year}"
    
    def determine_property_type(self, row):
        ptype = str(row.get("Property Type", "")).lower()
        ppath = str(row.get("Property Type Path", "")).lower()

        if "hdb" in ptype or "hdb" in ppath:
            return "HDB"
        if "executive condominium" in ptype or "executive condominium" in ppath:
            return "Executive Condominium"
        if "condo" in ptype or "apartment" in ppath:
            return "Condominium/Apartments"
        if "strata" in ptype or "strata" in ppath:
            return "Strata-Landed"
        if "landed" in ptype or "landed" in ppath:
            return "Landed"
        return "Other"
