import {
  BarChart,
  Callout,
  Grid,
  H1,
  H2,
  H3,
  Row,
  Stack,
  Stat,
  Table,
  Text,
} from "cursor/canvas";

type ShapeRow = {
  tile: string;
  tiles: number;
  kenc: number;
  kcmp: number;
  kdec: number;
  ksum: number;
  wenc: number;
  wdec: number;
  wall: number;
  bpp: number;
  bytes: number;
};

const SHAPES: ShapeRow[] = [{"tile": "4x4", "tiles": 129600, "kenc": 0.5130239725112915, "kcmp": 0.16998399794101715, "kdec": 0.2308799996972084, "ksum": 0.9159039780497551, "wenc": 4.400399999212823, "wdec": 2.205500000854954, "wall": 6.66570000066713, "bpp": 2.3613724922839507, "bytes": 4896542}, {"tile": "8x4", "tiles": 64800, "kenc": 0.5329599976539612, "kcmp": 0.10342399775981903, "kdec": 0.2544640004634857, "ksum": 0.9074880033731461, "wenc": 2.884499999709078, "wdec": 2.1319499974197242, "wall": 4.989650002244161, "bpp": 1.9144941165123457, "bytes": 3969895}, {"tile": "4x8", "tiles": 64800, "kenc": 0.4034239947795868, "kcmp": 0.10342399775981903, "kdec": 0.23244799673557281, "ksum": 0.7371679916977882, "wenc": 2.526199999920209, "wdec": 2.101900001434842, "wall": 4.542299999229726, "bpp": 1.9559384645061728, "bytes": 4055834}, {"tile": "8x8", "tiles": 32400, "kenc": 0.3511040061712265, "kcmp": 0.07577600330114365, "kdec": 0.33587199449539185, "ksum": 0.7576800100505352, "wenc": 2.5481499997113133, "wdec": 2.250649999041343, "wall": 4.759850002301391, "bpp": 1.6839134837962964, "bytes": 3491763}, {"tile": "16x8", "tiles": 16200, "kenc": 0.4238879978656769, "kcmp": 0.06143999844789505, "kdec": 0.56318399310112, "ksum": 1.0669600144028664, "wenc": 2.300000000104774, "wdec": 2.4812999999994645, "wall": 4.708750000645523, "bpp": 1.552078510802469, "bytes": 3218390}, {"tile": "8x16", "tiles": 16320, "kenc": 0.40755200386047363, "kcmp": 0.06143999844789505, "kdec": 0.546752005815506, "ksum": 1.0126719996333122, "wenc": 2.3070999995979946, "wdec": 2.4437000010948395, "wall": 4.750800000692834, "bpp": 1.5573133680555555, "bytes": 3229245}, {"tile": "16x16", "tiles": 8160, "kenc": 0.7038879990577698, "kcmp": 0.05427199974656105, "kdec": 0.9993279874324799, "ksum": 1.7468479610979557, "wenc": 2.4392999985138886, "wdec": 2.7411999999458203, "wall": 5.081499999505468, "bpp": 1.4888305362654322, "bytes": 3087239}, {"tile": "32x8", "tiles": 8100, "kenc": 0.7239680290222168, "kcmp": 0.05417599901556969, "kdec": 0.9840479791164398, "ksum": 1.7930079214274883, "wenc": 2.516950000426732, "wdec": 2.893550001317635, "wall": 5.418550001195399, "bpp": 1.5002787422839505, "bytes": 3110978}, {"tile": "16x32", "tiles": 4080, "kenc": 2.231808066368103, "kcmp": 0.04915200173854828, "kdec": 1.9179519414901733, "ksum": 4.147711895406246, "wenc": 3.8746000009268755, "wdec": 3.7517999990086537, "wall": 7.519099999626633, "bpp": 1.4575477430555555, "bytes": 3022371}, {"tile": "32x16", "tiles": 4080, "kenc": 1.3480960130691528, "kcmp": 0.050175998359918594, "kdec": 1.8948479890823364, "ksum": 3.2203839160501957, "wenc": 2.991499999552616, "wdec": 3.6279500000091502, "wall": 6.619449999561766, "bpp": 1.4664337384259258, "bytes": 3040797}, {"tile": "32x32", "tiles": 2040, "kenc": 2.437615990638733, "kcmp": 0.04915200173854828, "kdec": 3.736064076423645, "ksum": 6.23246394097805, "wenc": 4.108049999558716, "wdec": 5.476150001413771, "wall": 9.630850001485669, "bpp": 1.449278549382716, "bytes": 3005224}, {"tile": "64x16", "tiles": 2040, "kenc": 2.634224057197571, "kcmp": 0.04955200105905533, "kdec": 3.8978559970855713, "ksum": 6.6303199753165245, "wenc": 4.188899998553097, "wdec": 5.940900000496185, "wall": 10.143549996428192, "bpp": 1.4584784915123457, "bytes": 3024301}];

const PNG_MEDIAN = 3692297;
const QOI_MEDIAN = 3961338;
const RAW_BYTES = 6220800;

type ImageSizeRow = {
  image: string;
  png: number;
  qoi: number;
  pngEnc: number;
  pngDec: number;
  qoiEnc: number;
  qoiDec: number;
  codec: number;
  codecEnc: number;
  codecDec: number;
  rice816: number;
  rice3216: number;
  rice88: number;
};

const IMAGE_SIZES: ImageSizeRow[] = [{"image": "night", "png": 4841468, "qoi": 6092997, "pngEnc": 182.62905000119645, "pngDec": 50.96224999942933, "qoiEnc": 21.81014999951003, "qoiDec": 15.13850000083039, "codec": 4474329, "codecEnc": 3.709250000611064, "codecDec": 4.5886999996582745, "rice816": 4488200, "rice3216": 4474329, "rice88": 4603590}, {"image": "landscape", "png": 1877890, "qoi": 2478336, "pngEnc": 141.4595999995072, "pngDec": 29.279849999511498, "qoiEnc": 19.695349999892642, "qoiDec": 11.570499998924788, "codec": 1734762, "codecEnc": 2.886199999920791, "codecDec": 3.5917500008508796, "rice816": 1933023, "rice3216": 1734762, "rice88": 2120771}, {"image": "forest", "png": 4243347, "qoi": 5531299, "pngEnc": 171.4281500007928, "pngDec": 51.88369999996212, "qoiEnc": 20.74420000099053, "qoiDec": 14.891499997247593, "codec": 3774997, "codecEnc": 3.0082499997661216, "codecDec": 3.8616000001638895, "rice816": 3892060, "rice3216": 3774997, "rice88": 4088962}, {"image": "portrait", "png": 1351741, "qoi": 1678244, "pngEnc": 108.42724999929487, "pngDec": 30.086149999988265, "qoiEnc": 17.749899998307228, "qoiDec": 9.883650000119815, "codec": 1024699, "codecEnc": 2.3109499979909742, "codecDec": 3.2535999998799525, "rice816": 1252819, "rice3216": 1024699, "rice88": 1526772}, {"image": "harbor", "png": 3783203, "qoi": 3961338, "pngEnc": 164.19234999921173, "pngDec": 47.50234999846725, "qoiEnc": 21.13485000154469, "qoiDec": 15.053250001074048, "codec": 3175662, "codecEnc": 3.0207500003598398, "codecDec": 3.8725499998690793, "rice816": 3267334, "rice3216": 3175662, "rice88": 3445703}, {"image": "moraine", "png": 3692297, "qoi": 3839115, "pngEnc": 171.63094999887107, "pngDec": 51.262699998915195, "qoiEnc": 20.729449999635108, "qoiDec": 15.064649998748791, "codec": 3040797, "codecEnc": 2.991499999552616, "codecDec": 3.6279500000091502, "rice816": 3229245, "rice3216": 3040797, "rice88": 3491763}, {"image": "synthetic", "png": 2026808, "qoi": 4758160, "pngEnc": 186.50795000030485, "pngDec": 35.044799999013776, "qoiEnc": 19.484750000628992, "qoiDec": 14.808900001298753, "codec": 2605902, "codecEnc": 2.7401500010455493, "codecDec": 3.4590499999467283, "rice816": 3052216, "rice3216": 2605902, "rice88": 3527764}];

const BY_WALL = [...SHAPES].sort((a, b) => a.wall - b.wall);
const CATEGORIES = BY_WALL.map((row) => row.tile);

function fmt(value: number, digits = 3): string {
  return value.toFixed(digits);
}

function rowTone(tile: string): "success" | "info" | undefined {
  if (tile === "4x8" || tile === "4x8") return "success";
  if (tile === "32x16") return "info";
  return undefined;
}

export default function WllicBenchmark() {
  return (
    <Stack gap={24}>
      <Stack gap={8}>
        <H1>WLLIC tile shapes on 1080p</H1>
        <Text tone="secondary">
          Median over seven 1920×1080 images: six Wikimedia photos plus one
          synthetic photo. NVIDIA GeForce RTX 3090, Warp kernels timed with CUDA events over
          30 iterations after warmup. Wall times are host
          encode/decode over 20 iterations, including copies
          and packing. PNG is Pillow with the default compress_level 6. QOI is
          the reference qoi.h encoder compiled with /O2.
        </Text>
      </Stack>

      <Row gap={24} wrap>
        <Stat value="4x8" label={`Fastest wall clock, ${fmt(4.542299999229726)} ms`} tone="success" />
        <Stat value="4x8" label={`Fastest kernels, ${fmt(0.7371679916977882)} ms`} tone="success" />
        <Stat value="32x16" label={`Default tile, ${fmt(6.619449999561766)} ms`} />
        <Stat value={`${fmt(1.4572903596601454, 2)}×`} label="4x8 vs 32x16 wall speedup" />
      </Row>

      <Callout tone="info" title="Default stays 32x16">
        Encode and decode take tile_w and tile_h. The 10-byte header does not
        store tile size, so decode must use the same shape. Default is 32x16.
        Smaller tiles are faster and larger.
      </Callout>

      <Stack gap={8}>
        <H2>Codec versus PNG and QOI</H2>
        <Text tone="secondary">
          Default 32x16 WLLIC against Pillow PNG and reference QOI. Uncompressed
          1920×1080 RGB is {RAW_BYTES.toLocaleString()} bytes. Times are median
          end-to-end wall clocks.
        </Text>
        <Row gap={24} wrap>
          <Stat value={`${(PNG_MEDIAN / 1_000_000).toFixed(3)} MB`} label="Median PNG size" />
          <Stat value={`${(QOI_MEDIAN / 1_000_000).toFixed(3)} MB`} label="Median QOI size" />
          <Stat value={`${(3040797 / 1_000_000).toFixed(3)} MB`} label="Median 32x16 WLLIC" tone="success" />
          <Stat value={`${(3040797 / PNG_MEDIAN).toFixed(2)}×`} label="32x16 size versus PNG" />
          <Stat value={`${(3040797 / QOI_MEDIAN).toFixed(2)}×`} label="32x16 size versus QOI" />
        </Row>
        <Row gap={24} wrap>
          <Stat value={`${fmt(2.991499999552616)} / ${fmt(3.6279500000091502)} ms`} label="WLLIC 32x16 encode / decode" tone="success" />
          <Stat value={`${fmt(20.729449999635108, 1)} / ${fmt(14.891499997247593, 1)} ms`} label="QOI encode / decode" />
          <Stat value={`${fmt(171.4281500007928, 1)} / ${fmt(47.50234999846725, 1)} ms`} label="PNG encode / decode" />
          <Stat value="6 of 7" label="Images where 32x16 beats PNG on size" />
          <Stat value="7 of 7" label="Images where 32x16 beats QOI on size" />
        </Row>
        <H3>Median encode and decode time</H3>
        <BarChart
          categories={["WLLIC 32x16", "QOI", "PNG"]}
          series={[
            { name: "Encode", data: [2.991500, 20.729450, 171.428150], tone: "info" },
            { name: "Decode", data: [3.627950, 14.891500, 47.502350], tone: "neutral" },
          ]}
          height={280}
          valueSuffix=" ms"
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: codec. Vertical axis: median wall-clock time (ms).
          Source: same seven-image 1080p sweep, 20 iterations.
        </Text>
        <H3>Encoded file size by image</H3>
        <BarChart
          categories={IMAGE_SIZES.map((row) => row.image)}
          series={[
            { name: "PNG", data: IMAGE_SIZES.map((row) => Number((row.png / 1_000_000).toFixed(3))), tone: "warning" },
            { name: "QOI", data: IMAGE_SIZES.map((row) => Number((row.qoi / 1_000_000).toFixed(3))), tone: "neutral" },
            { name: "WLLIC 8x16", data: IMAGE_SIZES.map((row) => Number((row.rice816 / 1_000_000).toFixed(3))), tone: "info" },
            { name: "WLLIC 32x16", data: IMAGE_SIZES.map((row) => Number((row.rice3216 / 1_000_000).toFixed(3))), tone: "success" },
          ]}
          height={320}
          valueSuffix=" MB"
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: image. Vertical axis: encoded file size (MB, 1 MB =
          1,000,000 bytes). Source: same 1920×1080 set.
        </Text>
        <Table
          headers={["Image", "WLLIC 32x16", "PNG", "QOI", "WLLIC / PNG", "WLLIC / QOI", "WLLIC enc", "PNG enc", "QOI enc", "WLLIC dec", "PNG dec", "QOI dec"]}
          columnAlign={["left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right"]}
          striped
          rows={IMAGE_SIZES.map((row) => [
            row.image,
            `${row.codec.toLocaleString()} B`,
            `${row.png.toLocaleString()} B`,
            `${row.qoi.toLocaleString()} B`,
            `${(row.codec / row.png).toFixed(3)}×`,
            `${(row.codec / row.qoi).toFixed(3)}×`,
            `${fmt(row.codecEnc)} ms`,
            `${fmt(row.pngEnc, 1)} ms`,
            `${fmt(row.qoiEnc, 1)} ms`,
            `${fmt(row.codecDec)} ms`,
            `${fmt(row.pngDec, 1)} ms`,
            `${fmt(row.qoiDec, 1)} ms`,
          ])}
        />
        <Text size="small" tone="tertiary">
          Size ratios below 1 mean WLLIC is smaller. Times are end-to-end
          milliseconds for that image.
        </Text>
      </Stack>

      <Stack gap={8}>
        <H2>End-to-end wall time</H2>
        <H3>Encode plus decode, milliseconds</H3>
        <BarChart
          categories={CATEGORIES}
          series={[
            { name: "Encode wall", data: BY_WALL.map((row) => row.wenc), tone: "info" },
            { name: "Decode wall", data: BY_WALL.map((row) => row.wdec), tone: "neutral" },
          ]}
          stacked
          horizontal
          height={420}
          valueSuffix=" ms"
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: wall-clock time (ms). Vertical axis: tile width ×
          height. Source: NVIDIA GeForce RTX 3090, 20 wall iterations per image.
        </Text>
      </Stack>

      <Grid columns={2} gap={20}>
        <Stack gap={8}>
          <H2>GPU kernel time</H2>
          <H3>Encode, compact, and decode kernels</H3>
          <BarChart
            categories={CATEGORIES}
            series={[
              { name: "Encode kernel", data: BY_WALL.map((row) => row.kenc), tone: "info" },
              { name: "Compact kernel", data: BY_WALL.map((row) => row.kcmp), tone: "warning" },
              { name: "Decode kernel", data: BY_WALL.map((row) => row.kdec), tone: "neutral" },
            ]}
            stacked
            horizontal
            height={420}
            valueSuffix=" ms"
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: kernel time (ms). Vertical axis: tile shape.
            Compact cost grows with tile count.
          </Text>
        </Stack>
        <Stack gap={8}>
          <H2>Compressed size</H2>
          <H3>Median bytes per pixel</H3>
          <BarChart
            categories={CATEGORIES}
            series={[{ name: "Bytes per pixel", data: BY_WALL.map((row) => row.bpp), tone: "info" }]}
            horizontal
            height={420}
            valueSuffix=" B/px"
            showValues
          />
          <Text size="small" tone="tertiary">
            Horizontal axis: compressed size (bytes per pixel). Vertical axis:
            tile shape. Larger tiles keep more spatial context, so they
            compress better.
          </Text>
        </Stack>
      </Grid>

      <Stack gap={8}>
        <H2>Total encoded file size</H2>
        <H3>Median encoded bytes for one 1920×1080 image</H3>
        <BarChart
          categories={CATEGORIES}
          series={[
            {
              name: "Encoded file size",
              data: BY_WALL.map((row) => Number((row.bytes / 1_000_000).toFixed(3))),
              tone: "info",
            },
          ]}
          horizontal
          height={420}
          valueSuffix=" MB"
          showValues
          beginAtZero={false}
          referenceLines={[
            { value: PNG_MEDIAN / 1_000_000, label: "PNG median", tone: "warning" },
            { value: QOI_MEDIAN / 1_000_000, label: "QOI median", tone: "neutral" },
          ]}
        />
        <Text size="small" tone="tertiary">
          Horizontal axis: encoded file size (MB, 1 MB = 1,000,000 bytes).
          Vertical axis: tile shape. Size includes the 10-byte header, tile
          offset table, and Rice payload. Dashed lines are the median Pillow
          PNG and reference QOI sizes for the same images. Axis starts above
          zero so the cluster stays readable.
        </Text>
      </Stack>

      <Stack gap={8}>
        <H2>Median results by tile shape</H2>
        <Text tone="secondary">
          Sorted by combined wall time. Green marks the fastest wall or kernel
          shape. Blue marks the current 32x16 default.
        </Text>
        <Table
          headers={[
            "Tile",
            "Tiles",
            "Kernel encode",
            "Kernel decode",
            "Kernel total",
            "Wall encode",
            "Wall decode",
            "Wall total",
            "Encoded size",
            "vs PNG",
            "vs QOI",
            "B/px",
          ]}
          columnAlign={["left", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right", "right"]}
          rowTone={BY_WALL.map((row) => rowTone(row.tile))}
          striped
          rows={BY_WALL.map((row) => [
            row.tile,
            row.tiles.toLocaleString(),
            `${fmt(row.kenc)} ms`,
            `${fmt(row.kdec)} ms`,
            `${fmt(row.ksum)} ms`,
            `${fmt(row.wenc)} ms`,
            `${fmt(row.wdec)} ms`,
            `${fmt(row.wall)} ms`,
            `${row.bytes.toLocaleString()} B`,
            `${(row.bytes / PNG_MEDIAN).toFixed(3)}×`,
            `${(row.bytes / QOI_MEDIAN).toFixed(3)}×`,
            fmt(row.bpp),
          ])}
        />
        <Text size="small" tone="tertiary">
          Kernel total includes compact. Wall total is the median of per-image
          encode wall plus decode wall. Encoded size is the median complete
          file, including header and offset table. vs PNG and vs QOI divide
          that median size by the matching reference median. Tiles are for a
          1920×1080 frame, including partial edge tiles.
        </Text>
      </Stack>
    </Stack>
  );
}
