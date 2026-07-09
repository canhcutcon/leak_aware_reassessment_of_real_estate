from typing import List, Dict, Any
import pandas as pd
import logging

class DataValidator:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        required_columns: List[str],
        data_types: Dict[str, str]
    ) -> bool:
        """
        Validate a dataframe against required columns and data types.
        
        Args:
            df: DataFrame to validate
            required_columns: List of required column names
            data_types: Dictionary mapping column names to expected data types
            
        Returns:
            bool: True if validation passes, False otherwise
        """
        try:
            # Check required columns
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                self.logger.error(f"Missing required columns: {missing_columns}")
                return False

            # Check data types
            for column, expected_type in data_types.items():
                if column in df.columns:
                    actual_type = str(df[column].dtype)
                    if not self._check_type_compatibility(actual_type, expected_type):
                        self.logger.error(
                            f"Invalid data type for column {column}. "
                            f"Expected {expected_type}, got {actual_type}"
                        )
                        return False

            return True

        except Exception as e:
            self.logger.error(f"Error validating dataframe: {str(e)}")
            return False

    def _check_type_compatibility(self, actual_type: str, expected_type: str) -> bool:
        """
        Check if actual data type is compatible with expected type.
        
        Args:
            actual_type: Actual data type of the column
            expected_type: Expected data type
            
        Returns:
            bool: True if types are compatible, False otherwise
        """
        type_mapping = {
            'int64': ['int64', 'int32', 'int'],
            'float64': ['float64', 'float32', 'float'],
            'object': ['object', 'string'],
            'datetime64[ns]': ['datetime64[ns]', 'datetime'],
            'bool': ['bool', 'boolean']
        }

        return (
            actual_type in type_mapping.get(expected_type, [expected_type]) or
            expected_type in type_mapping.get(actual_type, [actual_type])
        )

    def check_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform data quality checks on the dataframe.
        
        Args:
            df: DataFrame to check
            
        Returns:
            Dictionary containing quality metrics
        """
        try:
            quality_metrics = {
                'total_rows': len(df),
                'null_counts': df.isnull().sum().to_dict(),
                'duplicate_rows': df.duplicated().sum(),
                'unique_values': {
                    col: df[col].nunique()
                    for col in df.columns
                }
            }
            
            return quality_metrics

        except Exception as e:
            self.logger.error(f"Error checking data quality: {str(e)}")
            return {} 