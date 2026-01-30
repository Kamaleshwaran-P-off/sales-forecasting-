"""
Enhanced Sales Forecasting - Multiple Methods
Includes: Moving Average, Exponential Smoothing, Seasonal Naive, and Trend-based models
All implemented without requiring external ML libraries
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

class AdvancedForecaster:
    """Enhanced sales forecasting with multiple baseline methods"""
    
    def __init__(self):
        self.data = None
        self.train_data = None
        self.test_data = None
        self.forecasts = {}
        
    def generate_sample_data(self, periods=730):
        """Generate realistic sales data with multiple components"""
        print("="*80)
        print("GENERATING SAMPLE SALES DATA")
        print("="*80)
        
        dates = pd.date_range(start='2022-01-01', periods=periods, freq='D')
        
        # Multiple components
        base_level = 1200
        trend = np.linspace(0, 300, periods)
        
        # Yearly seasonality (stronger in Q4)
        yearly_season = 150 * np.sin(2 * np.pi * np.arange(periods) / 365)
        yearly_season += 100 * np.sin(2 * np.pi * np.arange(periods) / 365 + np.pi/2)
        
        # Weekly pattern (weekend boost)
        weekly_pattern = []
        for i in range(periods):
            day_of_week = dates[i].dayofweek
            if day_of_week in [5, 6]:  # Weekend
                weekly_pattern.append(120)
            elif day_of_week in [0, 4]:  # Monday, Friday
                weekly_pattern.append(60)
            else:
                weekly_pattern.append(0)
        weekly_pattern = np.array(weekly_pattern)
        
        # Monthly promotional events
        promotions = np.zeros(periods)
        promo_days = np.random.choice(periods, size=36, replace=False)  # ~3 per month
        promotions[promo_days] = np.random.uniform(250, 500, size=36)
        
        # Holiday spikes (Thanksgiving, Black Friday, Christmas, etc.)
        for date_idx, date in enumerate(dates):
            if date.month == 11 and date.day in [24, 25, 26]:  # Black Friday weekend
                promotions[date_idx] += 400
            elif date.month == 12 and date.day in range(15, 26):  # Pre-Christmas
                promotions[date_idx] += 200
            elif date.month == 12 and date.day in range(26, 32):  # Post-Christmas
                promotions[date_idx] += 150
        
        # Random noise
        noise = np.random.normal(0, 40, periods)
        
        # Combine all components
        sales = base_level + trend + yearly_season + weekly_pattern + promotions + noise
        sales = np.maximum(sales, 500)  # Floor at $500
        
        self.data = pd.DataFrame({
            'ds': dates,
            'y': sales,
            'trend': base_level + trend,
            'seasonal': yearly_season,
            'weekly': weekly_pattern,
            'promotional': promotions,
            'day_of_week': [d.dayofweek for d in dates],
            'month': [d.month for d in dates],
            'is_weekend': [1 if d.dayofweek >= 5 else 0 for d in dates]
        })
        
        print(f"\n✓ Generated {periods} days of sales data")
        print(f"  Date range: {dates[0].date()} to {dates[-1].date()}")
        print(f"  Average sales: ${sales.mean():.2f}")
        print(f"  Std deviation: ${sales.std():.2f}")
        print(f"  Range: ${sales.min():.2f} - ${sales.max():.2f}")
        
        return self.data
    
    def split_data(self, test_days=146):
        """Split into train/test sets"""
        self.train_data = self.data[:-test_days].copy()
        self.test_data = self.data[-test_days:].copy()
        
        print(f"\n{'='*80}")
        print("DATA SPLIT")
        print(f"{'='*80}")
        print(f"Training set: {len(self.train_data)} days ({self.train_data['ds'].min().date()} to {self.train_data['ds'].max().date()})")
        print(f"Test set: {len(self.test_data)} days ({self.test_data['ds'].min().date()} to {self.test_data['ds'].max().date()})")
    
    def simple_moving_average(self, window=7):
        """Simple Moving Average forecast"""
        print(f"\n{'='*80}")
        print(f"SIMPLE MOVING AVERAGE (Window={window})")
        print(f"{'='*80}")
        
        predictions = []
        train_values = list(self.train_data['y'].values)
        
        for i in range(len(self.test_data)):
            if len(train_values) >= window:
                pred = np.mean(train_values[-window:])
            else:
                pred = np.mean(train_values)
            predictions.append(pred)
            
            # Rolling forecast: add actual value
            if i < len(self.test_data) - 1:
                train_values.append(self.test_data['y'].iloc[i])
        
        self.forecasts['SMA'] = {
            'predictions': np.array(predictions),
            'actual': self.test_data['y'].values,
            'dates': self.test_data['ds'].values
        }
        
        self._print_metrics('SMA', predictions, self.test_data['y'].values)
    
    def weighted_moving_average(self, window=7):
        """Weighted Moving Average (more weight to recent values)"""
        print(f"\n{'='*80}")
        print(f"WEIGHTED MOVING AVERAGE (Window={window})")
        print(f"{'='*80}")
        
        # Linear weights (more recent = higher weight)
        weights = np.arange(1, window + 1)
        weights = weights / weights.sum()
        
        predictions = []
        train_values = list(self.train_data['y'].values)
        
        for i in range(len(self.test_data)):
            if len(train_values) >= window:
                recent_values = train_values[-window:]
                pred = np.sum(recent_values * weights)
            else:
                pred = np.mean(train_values)
            predictions.append(pred)
            
            if i < len(self.test_data) - 1:
                train_values.append(self.test_data['y'].iloc[i])
        
        self.forecasts['WMA'] = {
            'predictions': np.array(predictions),
            'actual': self.test_data['y'].values,
            'dates': self.test_data['ds'].values
        }
        
        self._print_metrics('WMA', predictions, self.test_data['y'].values)
    
    def exponential_smoothing(self, alpha=0.3):
        """Exponential Smoothing"""
        print(f"\n{'='*80}")
        print(f"EXPONENTIAL SMOOTHING (alpha={alpha})")
        print(f"{'='*80}")
        
        predictions = []
        # Initialize with mean of training data
        level = self.train_data['y'].mean()
        
        for i in range(len(self.test_data)):
            predictions.append(level)
            
            # Update level with actual value
            if i < len(self.test_data) - 1:
                actual = self.test_data['y'].iloc[i]
                level = alpha * actual + (1 - alpha) * level
        
        self.forecasts['EXP'] = {
            'predictions': np.array(predictions),
            'actual': self.test_data['y'].values,
            'dates': self.test_data['ds'].values
        }
        
        self._print_metrics('EXP', predictions, self.test_data['y'].values)
    
    def seasonal_naive(self, season_length=7):
        """Seasonal Naive (use same day last week/year)"""
        print(f"\n{'='*80}")
        print(f"SEASONAL NAIVE (Season={season_length} days)")
        print(f"{'='*80}")
        
        predictions = []
        all_data = pd.concat([self.train_data, self.test_data])
        
        for i in range(len(self.test_data)):
            test_idx = len(self.train_data) + i
            # Look back by season_length
            if test_idx >= season_length:
                pred = all_data['y'].iloc[test_idx - season_length]
            else:
                pred = self.train_data['y'].mean()
            predictions.append(pred)
        
        self.forecasts['SNAIVE'] = {
            'predictions': np.array(predictions),
            'actual': self.test_data['y'].values,
            'dates': self.test_data['ds'].values
        }
        
        self._print_metrics('SNAIVE', predictions, self.test_data['y'].values)
    
    def linear_trend(self):
        """Linear Trend Model"""
        print(f"\n{'='*80}")
        print("LINEAR TREND MODEL")
        print(f"{'='*80}")
        
        # Fit linear trend to training data
        x = np.arange(len(self.train_data))
        y = self.train_data['y'].values
        
        # Simple linear regression
        x_mean = x.mean()
        y_mean = y.mean()
        
        slope = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean)**2)
        intercept = y_mean - slope * x_mean
        
        print(f"  Trend equation: y = {intercept:.2f} + {slope:.4f} * x")
        print(f"  Daily change: ${slope:.2f}")
        
        # Forecast
        x_test = np.arange(len(self.train_data), len(self.train_data) + len(self.test_data))
        predictions = intercept + slope * x_test
        
        self.forecasts['TREND'] = {
            'predictions': predictions,
            'actual': self.test_data['y'].values,
            'dates': self.test_data['ds'].values
        }
        
        self._print_metrics('TREND', predictions, self.test_data['y'].values)
    
    def ensemble_forecast(self):
        """Ensemble of all models (simple average)"""
        print(f"\n{'='*80}")
        print("ENSEMBLE MODEL (Average of all methods)")
        print(f"{'='*80}")
        
        # Get all predictions
        all_preds = []
        for model_name in ['SMA', 'WMA', 'EXP', 'SNAIVE', 'TREND']:
            if model_name in self.forecasts:
                all_preds.append(self.forecasts[model_name]['predictions'])
        
        # Average predictions
        ensemble_pred = np.mean(all_preds, axis=0)
        
        self.forecasts['ENSEMBLE'] = {
            'predictions': ensemble_pred,
            'actual': self.test_data['y'].values,
            'dates': self.test_data['ds'].values
        }
        
        self._print_metrics('ENSEMBLE', ensemble_pred, self.test_data['y'].values)
    
    def _print_metrics(self, model_name, predictions, actuals):
        """Calculate and print error metrics"""
        mae = np.mean(np.abs(actuals - predictions))
        rmse = np.sqrt(np.mean((actuals - predictions)**2))
        mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100
        
        # Direction accuracy (did we predict up/down correctly?)
        if len(actuals) > 1:
            actual_directions = np.diff(actuals) > 0
            pred_directions = np.diff(predictions) > 0
            direction_accuracy = np.mean(actual_directions == pred_directions) * 100
        else:
            direction_accuracy = 0
        
        print(f"\n  Performance Metrics:")
        print(f"    MAE:  ${mae:,.2f}")
        print(f"    RMSE: ${rmse:,.2f}")
        print(f"    MAPE: {mape:.2f}%")
        print(f"    Direction Accuracy: {direction_accuracy:.1f}%")
    
    def create_comprehensive_visualization(self):
        """Create detailed visualization with all forecasts"""
        print(f"\n{'='*80}")
        print("CREATING COMPREHENSIVE VISUALIZATIONS")
        print(f"{'='*80}")
        
        # Create outputs directory
        output_dir = os.path.join(os.getcwd(), 'outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        # Main comparison plot
        fig, axes = plt.subplots(3, 2, figsize=(20, 15))
        fig.suptitle('Sales Forecasting - Comprehensive Analysis', 
                     fontsize=20, fontweight='bold', y=0.995)
        
        colors = {
            'SMA': '#E63946',
            'WMA': '#F77F00',
            'EXP': '#FCBF49',
            'SNAIVE': '#06A77D',
            'TREND': '#118AB2',
            'ENSEMBLE': '#8B5CF6'
        }
        
        # Plot 1: All models comparison
        ax = axes[0, 0]
        ax.plot(self.train_data['ds'], self.train_data['y'], 
               'gray', alpha=0.3, linewidth=1, label='Training Data')
        ax.plot(self.test_data['ds'], self.test_data['y'], 
               'black', linewidth=2.5, label='Actual Sales', zorder=10)
        
        for model_name, forecast_data in self.forecasts.items():
            ax.plot(forecast_data['dates'], forecast_data['predictions'],
                   linewidth=2, linestyle='--', label=model_name,
                   color=colors.get(model_name, 'gray'), alpha=0.8)
        
        ax.set_title('All Models Comparison', fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax.set_ylabel('Sales ($)', fontsize=11, fontweight='bold')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.axvline(self.test_data['ds'].iloc[0], color='red', 
                  linestyle=':', linewidth=2, alpha=0.7, label='Train/Test Split')
        
        # Plot 2: Model performance comparison
        ax = axes[0, 1]
        model_names = []
        maes = []
        rmses = []
        
        for model_name, forecast_data in self.forecasts.items():
            mae = np.mean(np.abs(forecast_data['actual'] - forecast_data['predictions']))
            rmse = np.sqrt(np.mean((forecast_data['actual'] - forecast_data['predictions'])**2))
            model_names.append(model_name)
            maes.append(mae)
            rmses.append(rmse)
        
        x = np.arange(len(model_names))
        width = 0.35
        
        ax.bar(x - width/2, maes, width, label='MAE', color='#FF6B6B', alpha=0.8)
        ax.bar(x + width/2, rmses, width, label='RMSE', color='#4ECDC4', alpha=0.8)
        
        ax.set_title('Model Performance Metrics', fontsize=14, fontweight='bold', pad=10)
        ax.set_ylabel('Error ($)', fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Plots 3-6: Individual model details
        model_list = list(self.forecasts.keys())[:4]
        for idx, model_name in enumerate(model_list):
            row = 1 + idx // 2
            col = idx % 2
            ax = axes[row, col]
            
            forecast_data = self.forecasts[model_name]
            
            ax.plot(forecast_data['dates'], forecast_data['actual'],
                   'black', linewidth=2, label='Actual', zorder=10)
            ax.plot(forecast_data['dates'], forecast_data['predictions'],
                   linewidth=2, linestyle='--', label='Forecast',
                   color=colors.get(model_name, 'gray'))
            
            # Error band
            errors = forecast_data['actual'] - forecast_data['predictions']
            ax.fill_between(forecast_data['dates'], 
                           forecast_data['predictions'],
                           forecast_data['actual'],
                           alpha=0.2, color=colors.get(model_name, 'gray'))
            
            # Metrics
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors**2))
            
            ax.set_title(f'{model_name} Model | MAE: ${mae:.2f} | RMSE: ${rmse:.2f}',
                        fontsize=12, fontweight='bold', pad=10)
            ax.set_xlabel('Date', fontsize=10, fontweight='bold')
            ax.set_ylabel('Sales ($)', fontsize=10, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'comprehensive_forecasts.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {save_path}")
        
        return save_path
    
    def create_error_analysis(self):
        """Analyze forecast errors"""
        print("\nCreating error analysis visualization...")
        
        # Create outputs directory
        output_dir = os.path.join(os.getcwd(), 'outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Forecast Error Analysis', fontsize=18, fontweight='bold')
        
        # Plot 1: Error distribution
        ax = axes[0, 0]
        for model_name, forecast_data in self.forecasts.items():
            errors = forecast_data['actual'] - forecast_data['predictions']
            ax.hist(errors, bins=20, alpha=0.5, label=model_name, edgecolor='black')
        
        ax.set_title('Error Distribution', fontsize=14, fontweight='bold')
        ax.set_xlabel('Error ($)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axvline(0, color='red', linestyle='--', linewidth=2)
        
        # Plot 2: Absolute errors over time
        ax = axes[0, 1]
        for model_name, forecast_data in self.forecasts.items():
            errors = np.abs(forecast_data['actual'] - forecast_data['predictions'])
            ax.plot(forecast_data['dates'], errors, linewidth=2, 
                   label=model_name, alpha=0.7)
        
        ax.set_title('Absolute Errors Over Time', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax.set_ylabel('Absolute Error ($)', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Percentage errors
        ax = axes[1, 0]
        for model_name, forecast_data in self.forecasts.items():
            pct_errors = ((forecast_data['actual'] - forecast_data['predictions']) / 
                         forecast_data['actual']) * 100
            ax.plot(forecast_data['dates'], pct_errors, linewidth=2,
                   label=model_name, alpha=0.7)
        
        ax.set_title('Percentage Errors Over Time', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax.set_ylabel('Percentage Error (%)', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='red', linestyle='--', linewidth=2)
        
        # Plot 4: Cumulative errors
        ax = axes[1, 1]
        for model_name, forecast_data in self.forecasts.items():
            errors = forecast_data['actual'] - forecast_data['predictions']
            cumulative = np.cumsum(errors)
            ax.plot(forecast_data['dates'], cumulative, linewidth=2,
                   label=model_name, alpha=0.7)
        
        ax.set_title('Cumulative Errors', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=11, fontweight='bold')
        ax.set_ylabel('Cumulative Error ($)', fontsize=11, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color='red', linestyle='--', linewidth=2)
        
        plt.tight_layout()
        save_path = os.path.join(output_dir, 'error_analysis.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {save_path}")
        
        return save_path
    
    def generate_detailed_report(self):
        """Generate comprehensive text report"""
        print("\nGenerating detailed report...")
        
        # Create outputs directory
        output_dir = os.path.join(os.getcwd(), 'outputs')
        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, 'detailed_forecast_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("COMPREHENSIVE SALES FORECASTING REPORT\n")
            f.write("="*80 + "\n\n")
            
            # Executive Summary
            f.write("EXECUTIVE SUMMARY\n")
            f.write("-"*80 + "\n")
            f.write(f"Analysis Period: {self.data['ds'].min().date()} to {self.data['ds'].max().date()}\n")
            f.write(f"Total Days: {len(self.data)}\n")
            f.write(f"Training Period: {len(self.train_data)} days\n")
            f.write(f"Testing Period: {len(self.test_data)} days\n\n")
            
            f.write(f"Average Daily Sales: ${self.data['y'].mean():,.2f}\n")
            f.write(f"Sales Range: ${self.data['y'].min():,.2f} - ${self.data['y'].max():,.2f}\n")
            f.write(f"Standard Deviation: ${self.data['y'].std():,.2f}\n\n")
            
            # Model Rankings
            f.write("\nMODEL PERFORMANCE RANKING\n")
            f.write("-"*80 + "\n")
            
            # Calculate rankings
            rankings = []
            for model_name, forecast_data in self.forecasts.items():
                mae = np.mean(np.abs(forecast_data['actual'] - forecast_data['predictions']))
                rmse = np.sqrt(np.mean((forecast_data['actual'] - forecast_data['predictions'])**2))
                mape = np.mean(np.abs((forecast_data['actual'] - forecast_data['predictions']) / 
                              forecast_data['actual'])) * 100
                rankings.append((model_name, mae, rmse, mape))
            
            rankings.sort(key=lambda x: x[1])  # Sort by MAE
            
            f.write(f"{'Rank':<6} {'Model':<12} {'MAE':<12} {'RMSE':<12} {'MAPE':<10}\n")
            f.write("-"*80 + "\n")
            for rank, (model, mae, rmse, mape) in enumerate(rankings, 1):
                f.write(f"{rank:<6} {model:<12} ${mae:<11.2f} ${rmse:<11.2f} {mape:<10.2f}%\n")
            
            # Best model
            best_model = rankings[0][0]
            f.write(f"\n🏆 Best Performing Model: {best_model}\n")
            
            # Detailed metrics for each model
            f.write("\n" + "="*80 + "\n")
            f.write("DETAILED MODEL ANALYSIS\n")
            f.write("="*80 + "\n")
            
            for model_name, forecast_data in self.forecasts.items():
                f.write(f"\n{model_name} MODEL\n")
                f.write("-"*80 + "\n")
                
                errors = forecast_data['actual'] - forecast_data['predictions']
                abs_errors = np.abs(errors)
                
                mae = np.mean(abs_errors)
                rmse = np.sqrt(np.mean(errors**2))
                mape = np.mean(abs_errors / forecast_data['actual']) * 100
                max_error = np.max(abs_errors)
                
                f.write(f"Mean Absolute Error (MAE): ${mae:,.2f}\n")
                f.write(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}\n")
                f.write(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%\n")
                f.write(f"Maximum Error: ${max_error:,.2f}\n")
                f.write(f"Error Std Dev: ${np.std(errors):,.2f}\n")
                
                # Sample predictions
                f.write(f"\nSample Predictions (First 10 days):\n")
                f.write(f"{'Date':<12} {'Actual':<12} {'Predicted':<12} {'Error':<12}\n")
                f.write("-"*60 + "\n")
                for i in range(min(10, len(forecast_data['dates']))):
                    date = str(forecast_data['dates'][i])[:10]
                    actual = forecast_data['actual'][i]
                    pred = forecast_data['predictions'][i]
                    error = actual - pred
                    f.write(f"{date:<12} ${actual:<11,.2f} ${pred:<11,.2f} ${error:<11,.2f}\n")
            
            f.write("\n" + "="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"  ✓ Saved: {report_path}")
        return report_path


def main():
    """Main execution"""
    print("\n" + "="*80)
    print("ADVANCED SALES FORECASTING SYSTEM")
    print("="*80 + "\n")
    
    forecaster = AdvancedForecaster()
    
    # Generate data
    forecaster.generate_sample_data(periods=730)
    forecaster.split_data(test_days=146)
    
    # Train all models
    forecaster.simple_moving_average(window=7)
    forecaster.weighted_moving_average(window=7)
    forecaster.exponential_smoothing(alpha=0.3)
    forecaster.seasonal_naive(season_length=7)
    forecaster.linear_trend()
    forecaster.ensemble_forecast()
    
    # Create visualizations
    viz_files = []
    viz_files.append(forecaster.create_comprehensive_visualization())
    viz_files.append(forecaster.create_error_analysis())
    viz_files.append(forecaster.generate_detailed_report())
    
    print("\n" + "="*80)
    print("✓ ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nGenerated {len(viz_files)} output files")
    
    return viz_files


if __name__ == "__main__":
    outputs = main()