#!/usr/bin/env python3
"""Chinese lip-reading recognition system - Main entry point.

Usage:
    python run.py prepare    # Generate sample data for testing
    python run.py train      # Train the model
    python run.py app        # Launch web interface
    python run.py video <path>  # Predict from a video file
    python run.py all        # Prepare data + train + launch app
"""
import sys
import argparse
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run")


def main():
    parser = argparse.ArgumentParser(description="Chinese lip-reading system")
    parser.add_argument(
        "mode",
        choices=["prepare", "train", "app", "video", "all"],
        help="Operation mode",
    )
    parser.add_argument("video_path", nargs="?", help="Path to video file (video mode)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--samples", type=int, default=30, help="Samples per word")
    parser.add_argument("--port", type=int, default=7860, help="Web app port")
    parser.add_argument("--share", action="store_true", help="Share app publicly")

    args = parser.parse_args()

    if args.mode == "prepare":
        from data.prepare_cmlr import generate_sample_data
        logger.info("Generating sample data...")
        generate_sample_data(num_samples_per_word=args.samples)

    elif args.mode == "train":
        from config import PROCESSED_DIR
        from src.dataset import LipReadingDataset
        from src.train import train_model

        logger.info("Loading dataset...")
        dataset = LipReadingDataset(processed_dir=PROCESSED_DIR, augment=True)
        logger.info(f"Dataset size: {len(dataset)} samples")

        logger.info(f"Starting training for {args.epochs} epochs...")
        trainer, best_acc = train_model(dataset, epochs=args.epochs)
        logger.info(f"Training complete! Best accuracy: {best_acc:.2f}%")

    elif args.mode == "app":
        from app.app import app
        logger.info(f"Launching web interface on port {args.port}...")
        app.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)

    elif args.mode == "video":
        if not args.video_path:
            logger.error("Please provide a video path: python run.py video <path>")
            sys.exit(1)

        from src.predict import LipReader
        logger.info(f"Predicting from video: {args.video_path}")
        reader = LipReader()
        word, confidence, all_probs = reader.predict_from_video(args.video_path)
        print(f"\n识别结果: {word}")
        print(f"置信度: {confidence:.1%}")
        print("\nTop-5 预测:")
        for w, p in sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"  {w}: {p:.1%}")

    elif args.mode == "all":
        logger.info("=== Step 1: Prepare data ===")
        from data.prepare_cmlr import generate_sample_data
        generate_sample_data(num_samples_per_word=args.samples)

        logger.info("\n=== Step 2: Train model ===")
        from config import PROCESSED_DIR
        from src.dataset import LipReadingDataset
        from src.train import train_model

        dataset = LipReadingDataset(processed_dir=PROCESSED_DIR, augment=True)
        trainer, best_acc = train_model(dataset, epochs=args.epochs)
        logger.info(f"Training complete! Best accuracy: {best_acc:.2f}%")

        logger.info("\n=== Step 3: Launch web interface ===")
        from app.app import app
        logger.info(f"Launching on http://127.0.0.1:{args.port}")
        app.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
