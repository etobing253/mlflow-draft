import streamlit as st
import pandas as pd
import mlflow
import plotly.graph_objs as go
from sklearn.model_selection import train_test_split
from src.preprocess import cleaning_data_process
from src.transform import clean_price
from src.train import train_model


def retrain_model(additional_data):
    """
    Retrain the model with additional data
    """
    try:
        # End any existing active runs
        if mlflow.active_run():
            mlflow.end_run()
        
        # load the original data, for easier use it's in csv
        original_data = pd.read_csv('original_data.csv')
        
        # combine with new uploaded data
        combined_data = pd.concat([original_data, additional_data], ignore_index=True)
        
        # Clean price and preprocess data
        processed_data = clean_price(data=combined_data)
                
        # Split data
        X = processed_data.drop('price', axis=1)
        y = processed_data['price']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Preprocess training and testing data
        X_train = cleaning_data_process(data=X_train)
        X_test = cleaning_data_process(data=X_test)
        
        new_model, metrics = train_model(X_train, X_test, y_train, y_test)
            
        return {
            "status": "success",
            "metrics": metrics,
            "new_model": new_model,
            "total_data_size": len(combined_data)
        }
    
    except Exception as e:
        # logic if error
        if mlflow.active_run():
            mlflow.end_run(status="FAILED")
        
        st.error(f"Retraining failed: {e}")
        return {
            "status": "failed",
            "error": str(e)
        }


def fetch_mlflow_experiments():
    """
    Fetch all MLflow experiments and their runs.
    """
    # Get the client
    mlflow_client = mlflow.tracking.MlflowClient()
    
    # Fetch all experiments
    experiments = mlflow_client.search_experiments()
    
    # Prepare a list to store run details
    all_runs = []
    
    # Iterate through experiments
    for exp in experiments:
        # Search for runs in each experiment
        runs = mlflow_client.search_runs([exp.experiment_id])
        
        for run in runs:
            # Convert start time to datetime for proper sorting
            start_time = pd.to_datetime(run.info.start_time, unit='ms')
            
            # Extract relevant run information
            run_info = {
                'experiment_name': exp.name,
                'run_id': run.info.run_id,
                'start_time': start_time,
                'status': run.info.status,
                **run.data.metrics,  # Include all metrics
                **run.data.params   # Include all parameters
            }
            all_runs.append(run_info)
    
    # Convert to DataFrame
    df = pd.DataFrame(all_runs)
    
    # Sort by start time
    df = df.sort_values('start_time')
    
    return experiments, df


def display_monitoring_page(experiments, df):
    """
    Create a monitoring page for MLflow experiments with line plots.
    """
    st.header("Experiment Tracking Dashboard")
    
    # Experiment selection
    selected_experiments = st.multiselect(
        "Select Experiments",
        [exp.name for exp in experiments]
    )
    
    # Filter DataFrame if experiments are selected
    if selected_experiments:
        df_filtered = df[df['experiment_name'].isin(selected_experiments)]
    else:
        df_filtered = df
    
    # Metrics overview
    st.subheader("Experiment Metrics")
    
    # Dynamic metric selection
    available_metrics = [col for col in df_filtered.columns if col not in
                         ['experiment_name', 'run_id', 'start_time', 'status', 'experiment_name']]
    
    # Select metrics to visualize
    selected_metrics = st.multiselect(
        "Select Metrics to Track",
        available_metrics,
        default=['mse']
    )
    
    # Metrics line plot
    if selected_metrics:
        
        # Create a figure for line plots
        fig = go.Figure()
        
        # Create a line plot for each selected metric
        for metric in selected_metrics:
            
            # Group by experiment name for better visualization
            if 'experiment_name' in df_filtered.columns:
                for exp_name in df_filtered['experiment_name'].unique():
                    exp_data = df_filtered[df_filtered['experiment_name'] == exp_name]
                    fig.add_trace(go.Scatter(
                        x=exp_data['start_time'],
                        y=exp_data[metric],
                        mode='lines+markers',
                        name=f'{exp_name} - {metric}',
                        line=dict(width=2),
                        marker=dict(size=8)
                    ))
                    
            else:
                # Fallback if no experiment name
                fig.add_trace(go.Scatter(
                    x=df_filtered['start_time'],
                    y=df_filtered[metric],
                    mode='lines+markers',
                    name=metric,
                    line=dict(width=2),
                    marker=dict(size=8)
                ))
        
        fig.update_layout(
            title='Metric Progression Across Runs',
            xaxis_title='Run Start Time',
            yaxis_title='Metric Value',
            height=600,
            width=1000
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Runs table
    st.subheader("Experiment Runs")
    st.dataframe(df_filtered)
    
    # Additional insights
    st.subheader("Run Insights")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("Run Status")
        status_counts = df_filtered['status'].value_counts()
        st.bar_chart(status_counts)
    
    with col2:
        st.write("Experiments Distribution")
        exp_counts = df_filtered['experiment_name'].value_counts()
        st.bar_chart(exp_counts)


def retraining_page():
    st.title("House Price Model Retraining Interface")
    
    # File uploader
    st.header("Upload Additional Training Data")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    # Retrain button
    if uploaded_file is not None:
        # Read the uploaded CSV file
        additional_data = pd.read_csv(uploaded_file)
        
        # Display preview of uploaded data
        st.subheader("Uploaded Data Preview")
        st.dataframe(additional_data.head())
        
        # Columns to show basic statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Number of Rows", additional_data.shape[0])
        
        with col2:
            st.metric("Number of Columns", additional_data.shape[1])
        
        # Retrain button
        if st.button("Retrain Model with Uploaded Data"):
            # Trigger retraining
            retraining_result = retrain_model(additional_data)
            
            # Display results
            if retraining_result['status'] == 'success':
                st.success("Model Retrained Successfully!")
                st.write("Retraining Metrics:", retraining_result['metrics'])
                st.write("Total Training Data Size:", retraining_result['total_data_size'])

            else:
                st.error("Retraining Failed")
                st.write(retraining_result.get('error', 'Unknown error'))


def main():
    # Set MLflow tracking
    mlflow.set_tracking_uri("http://127.0.0.1:8080")
    mlflow.set_experiment("House Price Retraining")

    # Sidebar for navigation
    st.sidebar.title("House Price Model Dashboard")
    page = st.sidebar.radio("Navigate", ["Retraining", "Experiment Monitoring"])
    
    if page == "Retraining":
        retraining_page()
        
    else:
        # Fetch experiments for monitoring
        experiments, df = fetch_mlflow_experiments()
        display_monitoring_page(experiments, df)


if __name__ == "__main__":
    main()
