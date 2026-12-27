// Writes MP4 files with H.264 video and AAC sound, using the encoders of macOS.
#import <AVFoundation/AVFoundation.h>
#include <string>

#define API extern "C" __attribute__((visibility("default")))

static thread_local std::string problem;

API const char* ulm_movie_error() { return problem.c_str(); }

static int fail(NSString* what, NSError* error) {
  if (error) what = [NSString stringWithFormat:@"%@: %@", what, error.localizedDescription];
  problem = what.UTF8String;
  return -1;
}

static bool wait_for(AVAssetWriter* writer, AVAssetWriterInput* input) {
  while (!input.readyForMoreMediaData) {
    if (writer.status != AVAssetWriterStatusWriting) return false;
    usleep(500);
  }
  return true;
}

// frames are [count][height][width][3] in 8 bits. samples are [sample_count][2], and may be null.
API int ulm_movie_write(const char* path, const uint8_t* frames, int count, int height, int width,
                        double rate, const float* samples, int64_t sample_count,
                        int sample_rate) {
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:@(path)];
    [NSFileManager.defaultManager removeItemAtURL:url error:nil];
    NSError* error = nil;
    AVAssetWriter* writer = [AVAssetWriter assetWriterWithURL:url
                                                     fileType:AVFileTypeMPEG4
                                                        error:&error];
    if (!writer) return fail(@"cannot write the video", error);
    NSDictionary* look = @{
      AVVideoCodecKey : AVVideoCodecTypeH264,
      AVVideoWidthKey : @(width),
      AVVideoHeightKey : @(height),
      AVVideoCompressionPropertiesKey : @{
        // Close to what x264 needs for videos that look the same as their source.
        AVVideoAverageBitRateKey : @(int64_t(0.25 * width * height * rate)),
        AVVideoProfileLevelKey : AVVideoProfileLevelH264HighAutoLevel,
      },
      AVVideoColorPropertiesKey : @{
        AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
        AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2,
        AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
      },
    };
    AVAssetWriterInput* video = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                                   outputSettings:look];
    NSDictionary* format = @{
      (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
      (id)kCVPixelBufferWidthKey : @(width),
      (id)kCVPixelBufferHeightKey : @(height),
    };
    AVAssetWriterInputPixelBufferAdaptor* pixels = [AVAssetWriterInputPixelBufferAdaptor
        assetWriterInputPixelBufferAdaptorWithAssetWriterInput:video
                                   sourcePixelBufferAttributes:format];
    [writer addInput:video];
    AVAssetWriterInput* audio = nil;
    if (samples) {
      audio = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                                 outputSettings:@{
                                                   AVFormatIDKey : @(kAudioFormatMPEG4AAC),
                                                   AVSampleRateKey : @(sample_rate),
                                                   AVNumberOfChannelsKey : @2,
                                                   AVEncoderBitRateKey : @192000,
                                                 }];
      [writer addInput:audio];
    }
    if (![writer startWriting]) return fail(@"cannot write the video", writer.error);
    [writer startSessionAtSourceTime:kCMTimeZero];

    AudioStreamBasicDescription sound = {};
    sound.mSampleRate = sample_rate;
    sound.mFormatID = kAudioFormatLinearPCM;
    sound.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    sound.mBytesPerPacket = sound.mBytesPerFrame = 8;
    sound.mFramesPerPacket = 1;
    sound.mChannelsPerFrame = 2;
    sound.mBitsPerChannel = 32;
    CMAudioFormatDescriptionRef described = nullptr;
    if (samples)
      CMAudioFormatDescriptionCreate(nullptr, &sound, 0, nullptr, 0, nullptr, nullptr, &described);
    int64_t heard = 0;
    bool ok = true;
    // The file has sound and video next to each other, so they take turns here too.
    for (int f = 0; f <= count && ok; f++) {
      const int64_t until =
          !samples ? 0 : f == count ? sample_count
                                    : MIN(sample_count, int64_t((f + 1) / rate * sample_rate));
      if (until > heard) {
        const size_t size = (until - heard) * 8;
        CMBlockBufferRef block = nullptr;
        CMSampleBufferRef buffer = nullptr;
        CMBlockBufferCreateWithMemoryBlock(nullptr, nullptr, size, nullptr, nullptr, 0, size,
                                           kCMBlockBufferAssureMemoryNowFlag, &block);
        CMBlockBufferReplaceDataBytes(samples + heard * 2, block, 0, size);
        CMAudioSampleBufferCreateReadyWithPacketDescriptions(
            nullptr, block, described, until - heard, CMTimeMake(heard, sample_rate), nullptr,
            &buffer);
        ok = wait_for(writer, audio) && [audio appendSampleBuffer:buffer];
        CFRelease(buffer);
        CFRelease(block);
        heard = until;
      }
      if (f == count || !ok) break;
      CVPixelBufferRef picture = nullptr;
      CVPixelBufferPoolCreatePixelBuffer(nullptr, pixels.pixelBufferPool, &picture);
      if (!picture) {
        ok = false;
        break;
      }
      CVPixelBufferLockBaseAddress(picture, 0);
      uint8_t* base = (uint8_t*)CVPixelBufferGetBaseAddress(picture);
      const size_t stride = CVPixelBufferGetBytesPerRow(picture);
      const uint8_t* from = frames + size_t(f) * height * width * 3;
      for (int y = 0; y < height; y++) {
        uint8_t* to = base + y * stride;
        for (int x = 0; x < width; x++, from += 3, to += 4) {
          to[0] = from[2];
          to[1] = from[1];
          to[2] = from[0];
          to[3] = 255;
        }
      }
      CVPixelBufferUnlockBaseAddress(picture, 0);
      const CMTime time = CMTimeMakeWithSeconds(f / rate, 90000);
      ok = wait_for(writer, video) && [pixels appendPixelBuffer:picture withPresentationTime:time];
      CVPixelBufferRelease(picture);
    }
    if (described) CFRelease(described);
    if (!ok) {
      [writer cancelWriting];
      return fail(@"cannot write the video", writer.error);
    }
    [video markAsFinished];
    [audio markAsFinished];
    [writer endSessionAtSourceTime:CMTimeMakeWithSeconds(count / rate, 90000)];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [writer finishWritingWithCompletionHandler:^{
      dispatch_semaphore_signal(done);
    }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    if (writer.status != AVAssetWriterStatusCompleted)
      return fail(@"cannot write the video", writer.error);
    return 0;
  }
}
