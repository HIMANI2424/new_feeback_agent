#!/bin/bash
set -e

# ==============================================================================
# Azure Container Apps Automated Deployment Script
# ==============================================================================

# Define variables for Azure Resources
# (Change these values or pass them as environment variables if needed)
RESOURCE_GROUP=${RESOURCE_GROUP:-"rg-zavvis-agent"}
LOCATION=${LOCATION:-"eastus"}
ENV_NAME=${ENV_NAME:-"cae-zavvis-agent"}
APP_NAME=${APP_NAME:-"zavvis-agent-api"}
ACR_NAME=${ACR_NAME:-"crzavvisagent$RANDOM"}

echo "--------------------------------------------------------"
echo "🚀 Starting Deployment to Azure Container Apps..."
echo "--------------------------------------------------------"
echo "Resource Group:  $RESOURCE_GROUP"
echo "Location:        $LOCATION"
echo "Container App:   $APP_NAME"
echo "Environment:     $ENV_NAME"
echo "--------------------------------------------------------"

# 1. Provide a warning about login state
echo ""
echo "=> Checking Azure CLI login status..."
az account show > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "❌ You are not logged in! Please run 'az login' first."
    exit 1
fi

# 2. Extract Secrets from local .env
echo ""
echo "=> Loading local .env file securely securely..."
if [ -f ".env" ]; then
    # We create a secure string of env vars to pass to Azure
    AZURE_ENV_ARGS=""
    while IFS='=' read -r key value; do
        # Ignore comments and empty lines
        if [[ ! -z "$key" ]] && [[ ! "$key" == \#* ]]; then
            # Strip quotes from value to prevent double-quoting in CLI
            clean_value=$(echo "$value" | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")
            AZURE_ENV_ARGS="$AZURE_ENV_ARGS $key=$clean_value"
        fi
    done < .env
    echo "✅ Loaded environment variables."
else
    echo "⚠️  No .env file found in root directory! The container will deploy without secrets."
    AZURE_ENV_ARGS=""
fi

# 3. Deploy via Azure CLI 'up' command
echo ""
echo "=> Executing 'az containerapp up'..."
echo "   This will automatically build the local Dockerfile, create the Resource Group,"
echo "   provision an Azure Container Registry (ACR), and deploy the Container App."

az containerapp up \
  --name "$APP_NAME" \
  --source . \
  --resource-group "$RESOURCE_GROUP" \
  --location "$LOCATION" \
  --environment "$ENV_NAME" \
  --ingress external \
  --target-port 8000 \
  --env-vars $AZURE_ENV_ARGS

echo "--------------------------------------------------------"
echo "🎉 Deployment Complete!"
echo "--------------------------------------------------------"
echo "Check the Azure Portal or run:"
echo "   az containerapp show -n $APP_NAME -g $RESOURCE_GROUP --query properties.configuration.ingress.fqdn -o tsv"
echo "to retrieve the public URL of your new API."
