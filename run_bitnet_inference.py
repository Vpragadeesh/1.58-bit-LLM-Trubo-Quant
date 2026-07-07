import subprocess
import os
import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="BitNet GGUF Inference Wrapper")
    parser.add_argument("--model", type=str, default="models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf", help="Path to the GGUF model")
    parser.add_argument("--prompt", type=str, default=None, help="The prompt to send to the model (runs in one-shot mode unless --chat is specified)")
    parser.add_argument("--chat", action="store_true", help="Run in interactive chat/conversation mode")
    parser.add_argument("--n-predict", type=int, default=128, help="Number of tokens to predict")
    parser.add_argument("--temp", type=float, default=0.7, help="Temperature for generation")
    parser.add_argument("--threads", type=int, default=4, help="Number of CPU threads to use")
    
    args = parser.parse_args()

    # Find the compiled binary
    possible_binaries = [
        "BitNet_src/build/bin/llama-cli",
        "BitNet_src/build/bin/main",
        "BitNet/build/bin/llama-cli",
        "BitNet/build/bin/main"
    ]
    
    binary_path = None
    for path in possible_binaries:
        if os.path.exists(path):
            binary_path = path
            break
            
    if binary_path is None:
        print("Error: Could not find the compiled bitnet/llama.cpp binary.")
        print("Please ensure you have built the BitNet repository successfully.")
        sys.exit(1)

    if not os.path.exists(args.model):
        print(f"Error: Model file '{args.model}' not found.")
        sys.exit(1)

    is_chat = args.chat or (args.prompt is None)

    command = [
        binary_path,
        "-m", args.model,
        "-n", str(args.n_predict),
        "--temp", str(args.temp),
        "-t", str(args.threads)
    ]

    if is_chat:
        system_prompt = args.prompt if args.prompt is not None else "You are a helpful assistant."
        command.extend(["-cnv", "-p", system_prompt, "-co"])
        print("Starting TurboQuant BitNet Chat (Ctrl+C to exit, press Enter on empty line to submit)...")
    else:
        command.extend(["-p", args.prompt])
        print(f"Running inference with {binary_path}...")
    
    print(f"Command: {' '.join(command)}\n")
    print("-" * 50)
    
    try:
        # Run the command and let it take over stdin/stdout for interactive typing
        process = subprocess.Popen(
            command,
            stdin=sys.stdin,
            stdout=sys.stdout,
            stderr=sys.stderr,
            text=True
        )
        process.wait()
    except KeyboardInterrupt:
        print("\nInference interrupted by user.")
        process.terminate()
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()
