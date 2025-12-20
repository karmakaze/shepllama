#!/bin/bash

APP_NAME="shepllama"

# Define targets as "OS/ARCH" pairs
targets=(
    "linux/amd64"
    "linux/arm64"
    "windows/amd64"
    "darwin/amd64"
    "darwin/arm64"
)

for target in "${targets[@]}"; do
    # Split the target into OS and ARCH
    IFS="/" read -r -a parts <<< "$target"
    GOOS="${parts[0]}"
    GOARCH="${parts[1]}"

    # Determine output file name
    output_name="${APP_NAME}-${GOOS}-${GOARCH}"
    if [ "$GOOS" == "windows" ]; then
        output_name+=".exe"
    fi

    echo "Building for $GOOS/$GOARCH..."
    env GOOS=$GOOS GOARCH=$GOARCH go build -o "dist/$output_name" main.go
done

echo "Done! Binaries are in the 'dist' folder."
