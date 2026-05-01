package main

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/schollz/progressbar/v3"
	"github.com/urfave/cli/v2"
	"gopkg.in/yaml.v3"
)

//go:embed config.default.yaml
var defaultConfigData []byte

// Config holds application settings for transforms, encoding, and resources.
type Config struct {
	Transforms struct {
		Speed struct {
			Enabled bool
			Prob    float64
			Range   [2]float64
		}
		Crop struct {
			Enabled  bool
			Prob     float64
			RangePct [2]float64
		}
		Mirror struct {
			Enabled bool
			Prob    float64
			Axes    []string
		}
		Color struct {
			Brightness struct {
				Enabled bool
				Prob    float64
				Range   [2]float64
			}
			Contrast struct {
				Enabled bool
				Prob    float64
				Range   [2]float64
			}
			Saturation struct {
				Enabled bool
				Prob    float64
				Range   [2]float64
			}
		}
	}
	Encoding struct {
		CRF              int
		Preset           string
		AudioKbps        int
		Faststart        bool
		MaxOutResolution string
	}
	Resources struct {
		CPUBudgetPct     int
		MaxWorkers       int
		MinThreads       int
		MaxThreads       int
		BenchmarkSamples int
	}
	GPU struct {
		Enabled        bool
		Preferred      []string
		TestTimeoutSec int
		Fallback       bool
	}
	General struct {
		Extensions []string
		Verbose    bool
	}
}

// LoadConfig loads configuration from config.yaml or embedded defaults.
func LoadConfig(_ string) (cfg Config, err error) {
	data := defaultConfigData
	if info, e := os.Stat("config.yaml"); e == nil && !info.IsDir() {
		data, err = os.ReadFile("config.yaml")
		if err != nil {
			return cfg, fmt.Errorf("read local config: %w", err)
		}
	}
	if err = yaml.Unmarshal(data, &cfg); err != nil {
		return cfg, fmt.Errorf("parse yaml: %w", err)
	}
	// Валидация и клиппинг
	clampInt := func(v, min, max int) int {
		if v < min {
			return min
		}
		if v > max {
			return max
		}
		return v
	}
	cfg.Encoding.CRF = clampInt(cfg.Encoding.CRF, 18, 23)
	cfg.Resources.MaxWorkers = clampInt(cfg.Resources.MaxWorkers, 1, 32)
	cfg.Resources.CPUBudgetPct = clampInt(cfg.Resources.CPUBudgetPct, 50, 95)
	return cfg, nil
}

// FileMeta stores metadata extracted from a video file.
type FileMeta struct {
	Path          string
	DurationMs    int64
	Width, Height int
	FPS           float64
}

// TransformProfile contains generated randomization parameters for a single file.
type TransformProfile struct {
	Speed      float64
	CropPX     int
	Mirror     string // "h", "v", "none"
	Brightness float64
	Contrast   float64
	Saturation float64
}

// probeEnv detects hardware capabilities and calculates worker limits.
func probeEnv(cfg Config) (cores int, maxWorkers int) {
	cores = runtime.NumCPU()
	if cores == 0 {
		cores = 4
	}
	budget := float64(cores) * float64(cfg.Resources.CPUBudgetPct) / 100.0
	maxWorkers = int(budget / float64(cfg.Resources.MinThreads+1))
	maxWorkers = clampInt(maxWorkers, 1, cfg.Resources.MaxWorkers)
	return
}

// scanFiles recursively finds video files and extracts metadata.
func scanFiles(input string, exts []string) ([]FileMeta, error) {
	var files []FileMeta
	extMap := make(map[string]bool)
	for _, e := range exts {
		extMap[e] = true
	}

	err := filepath.WalkDir(input, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || !extMap[strings.ToLower(filepath.Ext(p))] {
			return nil
		}
		meta, e := probeFileMeta(p)
		if e != nil {
			return fmt.Errorf("probe %s: %w", p, e)
		}
		files = append(files, meta)
		return nil
	})
	return files, err
}

// probeFileMeta extracts duration and resolution using ffprobe.
func probeFileMeta(path string) (FileMeta, error) {
	out, err := exec.Command("ffprobe", "-v", "quiet", "-print_format", "json",
		"-show_entries", "format=duration", "-show_entries", "stream=width,height,r_frame_rate", path).Output()
	if err != nil {
		return FileMeta{}, err
	}

	var res struct {
		Streams []struct {
			Width      int
			Height     int
			RFrameRate string
		} `json:"streams"`
		Format struct{ Duration string } `json:"format"`
	}
	if err = json.Unmarshal(out, &res); err != nil || len(res.Streams) == 0 {
		return FileMeta{}, errors.New("invalid ffprobe output")
	}
	s := res.Streams[0]
	fps, _ := strconv.ParseFloat(strings.Split(s.RFrameRate, "/")[0], 64)
	durMs := int64(0)
	if d, e := strconv.ParseFloat(res.Format.Duration, 64); e == nil {
		durMs = int64(d * 1000)
	}
	return FileMeta{Path: path, DurationMs: durMs, Width: s.Width, Height: s.Height, FPS: fps}, nil
}

// calibrate runs a quick benchmark to estimate encoding performance.
func calibrate(sample string, _ Config) (msPerFrame float64, err error) {
	start := time.Now()
	cmd := exec.Command("ffmpeg", "-threads", "1", "-i", sample,
		"-c:v", "libx264", "-preset", "medium", "-f", "null", "-")
	cmd.Stdout, cmd.Stderr = nil, nil
	if err = cmd.Run(); err != nil {
		return 0, err
	}
	msPerFrame = float64(time.Since(start).Milliseconds()) / 30.0
	return msPerFrame, nil
}

// detectGPU checks for available hardware encoders.
func detectGPU(cfg Config) (encoder string, ok bool) {
	if !cfg.GPU.Enabled {
		return "", false
	}
	out, _ := exec.Command("ffmpeg", "-encoders").Output()
	lines := strings.Split(string(out), "\n")
	for _, pref := range cfg.GPU.Preferred {
		for _, line := range lines {
			if strings.Contains(line, pref) {
				testCtx, cancel := context.WithTimeout(context.Background(), time.Duration(cfg.GPU.TestTimeoutSec)*time.Second)
				testCmd := exec.CommandContext(testCtx, "ffmpeg", "-f", "lavfi", "-i", "nullsrc=s=640x360:d=1",
					"-c:v", pref, "-f", "null", "-")
				if testCmd.Run() == nil {
					cancel()
					return pref, true
				}
				cancel()
				break
			}
		}
	}
	return "", false
}

// generateTransform creates a randomization profile based on config and file hash.
func generateTransform(meta FileMeta, cfg Config) TransformProfile {
	seedBytes := sha256.Sum256([]byte(meta.Path + time.Now().Format(time.RFC3339Nano)))
	rng := rand.New(rand.NewChaCha8(seedBytes))

	p := TransformProfile{Speed: 1.0, Mirror: "none"}

	if cfg.Transforms.Speed.Enabled && rng.Float64() < cfg.Transforms.Speed.Prob {
		delta := cfg.Transforms.Speed.Range[0] + rng.Float64()*(cfg.Transforms.Speed.Range[1]-cfg.Transforms.Speed.Range[0])
		p.Speed = 1.0 + delta
	}
	if cfg.Transforms.Crop.Enabled && rng.Float64() < cfg.Transforms.Crop.Prob {
		pct := cfg.Transforms.Crop.RangePct[0] + rng.Float64()*(cfg.Transforms.Crop.RangePct[1]-cfg.Transforms.Crop.RangePct[0])
		p.CropPX = int(float64(meta.Width) * pct / 100.0 / 2.0)
		if p.CropPX < 2 {
			p.CropPX = 2
		}
	}
	if cfg.Transforms.Mirror.Enabled && rng.Float64() < cfg.Transforms.Mirror.Prob {
		p.Mirror = cfg.Transforms.Mirror.Axes[rng.IntN(len(cfg.Transforms.Mirror.Axes))]
	}
	if cfg.Transforms.Color.Brightness.Enabled && rng.Float64() < cfg.Transforms.Color.Brightness.Prob {
		p.Brightness = cfg.Transforms.Color.Brightness.Range[0] + rng.Float64()*(cfg.Transforms.Color.Brightness.Range[1]-cfg.Transforms.Color.Brightness.Range[0])
	}
	if cfg.Transforms.Color.Contrast.Enabled && rng.Float64() < cfg.Transforms.Color.Contrast.Prob {
		p.Contrast = cfg.Transforms.Color.Contrast.Range[0] + rng.Float64()*(cfg.Transforms.Color.Contrast.Range[1]-cfg.Transforms.Color.Contrast.Range[0])
	}
	if cfg.Transforms.Color.Saturation.Enabled && rng.Float64() < cfg.Transforms.Color.Saturation.Prob {
		p.Saturation = cfg.Transforms.Color.Saturation.Range[0] + rng.Float64()*(cfg.Transforms.Color.Saturation.Range[1]-cfg.Transforms.Color.Saturation.Range[0])
	}
	return p
}

// runPipeline orchestrates the worker pool and processing logic.
func runPipeline(ctx context.Context, files []FileMeta, cfg Config, gpuEnc string, bar *progressbar.ProgressBar) {
	var wg sync.WaitGroup
	sem := make(chan struct{}, clampInt(runtime.NumCPU()/2, 1, cfg.Resources.MaxWorkers))
	threads := clampInt(runtime.NumCPU()/cap(sem), cfg.Resources.MinThreads, cfg.Resources.MaxThreads)

	for _, meta := range files {
		select {
		case sem <- struct{}{}:
		case <-ctx.Done():
			return
		}
		wg.Add(1)
		go func(m FileMeta) {
			defer wg.Done()
			defer func() { <-sem }()

			profile := generateTransform(m, cfg)
			outPath := filepath.Join(filepath.Dir(m.Path), "uniq_"+filepath.Base(m.Path))
			tmpPath := outPath + ".tmp"
			timeout := time.Duration(m.DurationMs)*3/2 + 30*time.Second
			cmdCtx, cancel := context.WithTimeout(ctx, timeout)
			defer cancel()

			args := buildFFmpegArgs(m, profile, cfg, gpuEnc, threads, tmpPath)
			cmd := exec.CommandContext(cmdCtx, "ffmpeg", args...)
			cmd.Stdout, cmd.Stderr = nil, nil
			err := cmd.Run()
			if err != nil {
				if cfg.GPU.Fallback && gpuEnc != "" {
					args = buildFFmpegArgs(m, profile, cfg, "", threads, tmpPath)
					cmd = exec.CommandContext(cmdCtx, "ffmpeg", args...)
					cmd.Stdout, cmd.Stderr = nil, nil
					err = cmd.Run()
				}
				if err != nil {
					bar.Describe(fmt.Sprintf("❌ %s: %v", m.Path, err))
					return
				}
			}

			// ExifTool strip
			if err := exec.CommandContext(cmdCtx, "exiftool", "-all=", "-overwrite_original", tmpPath).Run(); err != nil {
				fmt.Fprintf(os.Stderr, "⚠️ exiftool warning: %v\n", err)
			}

			// Atomic rename
			if err := os.Rename(tmpPath, outPath); err != nil {
				bar.Describe(fmt.Sprintf("❌ %s: rename failed", m.Path))
				return
			}

			bar.Describe(fmt.Sprintf("✅ %s", filepath.Base(outPath)))
		}(meta)
	}
	wg.Wait()
}

// buildFFmpegArgs constructs the command line arguments for ffmpeg.
func buildFFmpegArgs(meta FileMeta, p TransformProfile, cfg Config, gpuEnc string, threads int, out string) []string {
	vf := ""
	if p.Mirror == "horizontal" {
		vf += "hflip,"
	}
	if p.Mirror == "vertical" {
		vf += "vflip,"
	}
	if p.CropPX > 0 {
		w := meta.Width - p.CropPX*2
		h := meta.Height - p.CropPX*2
		vf += fmt.Sprintf("crop=%d:%d:%d:%d,", w, h, p.CropPX, p.CropPX)
	}
	if p.Brightness != 0 || p.Contrast != 0 || p.Saturation != 0 {
		vf += fmt.Sprintf("eq=contrast=%.2f:brightness=%.2f:saturation=%.2f,", 1.0+p.Contrast, p.Brightness, 1.0+p.Saturation)
	}
	if p.Speed != 1.0 {
		vf += fmt.Sprintf("setpts=PTS/%.3f,", p.Speed)
	}
	if vf != "" {
		vf = strings.TrimSuffix(vf, ",")
	}

	af := ""
	if p.Speed != 1.0 {
		af = fmt.Sprintf("atempo=%.3f", p.Speed)
	}

	encFlags := []string{"-c:v", "libx264", "-crf", strconv.Itoa(cfg.Encoding.CRF), "-preset", cfg.Encoding.Preset}
	if gpuEnc != "" {
		encFlags = []string{"-c:v", gpuEnc, "-cq", strconv.Itoa(cfg.Encoding.CRF), "-preset", "p4", "-tune", "hq"}
		if strings.Contains(gpuEnc, "vaapi") {
			encFlags = []string{"-c:v", gpuEnc, "-qp", strconv.Itoa(cfg.Encoding.CRF), "-profile", "main"}
		}
		if strings.Contains(gpuEnc, "qsv") {
			encFlags = []string{"-c:v", gpuEnc, "-q", strconv.Itoa(cfg.Encoding.CRF), "-preset", "fast"}
		}
	}

	args := []string{"-y", "-threads", strconv.Itoa(threads), "-i", meta.Path}
	if vf != "" {
		args = append(args, "-vf", vf)
	}
	if af != "" {
		args = append(args, "-af", af)
	}
	args = append(args, encFlags...)
	args = append(args, "-pix_fmt", "yuv420p")
	if cfg.Encoding.Faststart {
		args = append(args, "-movflags", "+faststart")
	}
	args = append(args, "-c:a", "aac", "-b:a", fmt.Sprintf("%dk", cfg.Encoding.AudioKbps), "-ar", "48000", "-map_metadata", "-1", out)
	return args
}

// clampInt restricts a value to a min-max range.
func clampInt(v, min, max int) int {
	if v < min {
		return min
	}
	if v > max {
		return max
	}
	return v
}

func main() {
	app := &cli.App{
		Name:  "tiktok-uniq",
		Usage: "Batch video uniquizer & optimizer for social platforms",
		Flags: []cli.Flag{
			&cli.StringFlag{Name: "input", Aliases: []string{"i"}, Usage: "Input directory", Required: true},
			&cli.StringFlag{Name: "output", Aliases: []string{"o"}, Usage: "Output directory (defaults to input)", Required: false},
			&cli.BoolFlag{Name: "verbose", Aliases: []string{"v"}, Usage: "Detailed logs & FFmpeg commands", Required: false},
		},
		Action: func(c *cli.Context) error {
			cfg, err := LoadConfig("config.yaml")
			if err != nil {
				return fmt.Errorf("config: %w", err)
			}
			cfg.General.Verbose = c.Bool("verbose")

			input := c.String("input")
			output := c.String("output")
			if output == "" {
				output = input
			}

			ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
			defer stop()

			fmt.Println("🔍 Probing environment...")
			cores, maxWorkers := probeEnv(cfg)
			fmt.Printf("   CPU: %d cores | Workers limit: %d\n", cores, maxWorkers)

			fmt.Println("📁 Scanning files...")
			files, err := scanFiles(input, cfg.General.Extensions)
			if err != nil {
				return fmt.Errorf("scan: %w", err)
			}
			if len(files) == 0 {
				return fmt.Errorf("no supported files in %s", input)
			}
			fmt.Printf("   Found: %d files\n", len(files))

			fmt.Println("⚡ Calibrating...")
			msPerFrame, err := calibrate(files[len(files)/2].Path, cfg)
			if err != nil {
				fmt.Println("   ⚠️  Calibration failed, using safe defaults")
				msPerFrame = 15.0
			} else {
				fmt.Printf("   Perf: %.1f ms/frame (est)\n", msPerFrame)
			}

			gpuEnc, gpuOk := detectGPU(cfg)
			if gpuOk {
				fmt.Printf("🚀 GPU detected: %s\n", gpuEnc)
			} else {
				fmt.Println("🖥️  Using CPU encoder")
			}

			fmt.Printf("📊 Pool: %d workers × %d threads | CRF: %d\n", maxWorkers, clampInt(runtime.NumCPU()/maxWorkers, 1, 4), cfg.Encoding.CRF)

			bar := progressbar.NewOptions(len(files),
				progressbar.OptionSetDescription("Processing..."),
				progressbar.OptionSetWriter(os.Stderr),
				progressbar.OptionShowBytes(false),
				progressbar.OptionSetWidth(30),
				progressbar.OptionThrottle(65*time.Millisecond),
				progressbar.OptionShowCount(),
				progressbar.OptionOnCompletion(func() { fmt.Fprintln(os.Stderr, "") }),
			)

			fmt.Println("🔄 Starting pipeline...")
			runPipeline(ctx, files, cfg, gpuEnc, bar)
			fmt.Println("✅ Done.")
			return nil
		},
	}
	if err := app.Run(os.Args); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
