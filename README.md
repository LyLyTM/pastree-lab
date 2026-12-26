# pastree-lab

Mô hình hữu hạn **chính xác** (số hữu tỉ `Fraction`, thư viện chuẩn thuần)
của cây suy đoán (speculative decoding tree) chấm điểm bằng cặp token kề
kiểu PASTree, tự hình thức hoá từ abstract của bài
[PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters](https://arxiv.org/abs/2612.38485)
(Soohyun Cha, Joonseok Oh, Jungwon Lee, Eunji Jeong, Jijoong Moon,
arXiv:2612.38485, nộp 23/12/2026).

> Chỉ đọc abstract. Bản cài đặt SGLang, kernel attention/gated delta net
> và các con số tăng tốc 1,17x/1,14x của bài báo **không** được tái lập
> ở đây. Mọi con số dưới đây là của mô hình nhỏ tự định nghĩa trong repo.

## Mô hình

- Đích (target): chuỗi Markov bậc một trên vocab `V` token, phân phối
  token đầu `q0`, chuyển đổi `P[a][b] = P(next=b | prev=a)`, mọi xác
  suất là `Fraction` exact.
- Cây draft: tập đường đi token đóng theo tiền tố (prefix-closed), sâu
  tối đa `L`, tối đa `B` nút. Verify chấp nhận đường draft dài nhất khớp
  chuỗi đích lấy mẫu, nên `E[accepted] = Σ_{nút} P(đường đích = nút)`,
  cộng 1 token bonus mỗi vòng.
- Drafter block song song: biết marginal từng vị trí `m_d(token)` exact
  nhưng xếp hạng tại một vị trí không đổi theo token trước — điểm nút
  marginal `Π m_d(path[d])`.
- Điểm cặp (pairwise): xấp xỉ có điều kiện `s(a,b)`, điểm nút
  `q0[path[0]] · Π s(path[d-1], path[d])`. Khi `s = P`, điểm nút bằng
  đúng xác suất đường thật.
- Bộ dựng cây: greedy mở nút biên điểm cao nhất (marginal/pairwise),
  chuỗi đơn, và DP exact tối ưu theo ngân sách nút hoặc ngân sách chi
  phí theo topology (chi phí nút theo độ sâu). DP nhân thang số nguyên
  nên exact mà vẫn nhanh.

## Phát hiện chính (exact, census/DP)

- **Greedy pairwise với điểm cặp exact = cây tối ưu DP, luôn luôn trong
  kiểm chứng**: mọi họ chuỗi (sticky/alt/peaky/indep/skew/uniform,
  B=1..30) và census 300 chuỗi hữu tỉ ngẫu nhiên (V=3, L=4, B=12) đều
  cho pairwise greedy trùng optimum 300/300, gap đúng 0. Trực giác:
  giá trị nút (xác suất đường) giảm dọc mọi đường đi, nên mở nút biên
  giá trị cao nhất không bao giờ phải hối hận trong mô hình này — phần
  khó của bài toán thật nằm ở chất lượng điểm cặp và chi phí verify,
  không nằm ở thuật toán chọn cây.
- **Marginal mù ngữ cảnh một cách đo được**: census trên, marginal greedy
  chỉ tối ưu 11/300 chuỗi, gap trung bình 0,1826, lớn nhất 0,7884;
  pairwise thắng marginal 289/300. Khi marginal đều (sticky/alt/peaky:
  mọi `m_d` đều `(1/3,1/3,1/3)` dù `P(stay)=3/5` hay `4/5`), điểm
  marginal chỉ phụ thuộc độ sâu nên cây marginal thành **breadth-first**:
  B=20, L=5 cây không bao giờ tới sâu 4, `P(accepted>=4)=0`, trong khi
  cây pairwise tới sâu 5 với `P(accepted=5)=0,0864`. E[accepted] sticky
  B=20: marginal 2,2933 so pairwise/tối ưu 2,6624; peaky: 2,3067 so
  3,5283. Phá hoà ngẫu nhiên không cứu được (trung bình ~2,296 trên 200
  cây seeded, ước lượng) — thông tin bị mất là có điều kiện, không phải
  thứ tự phá hoà.
- **Không có điều kiện thì không có khoảng cách**: chuỗi độc lập và đều
  cho marginal = pairwise = tối ưu exact mọi B. Toàn bộ lợi thế pairwise
  đến từ cấu trúc có điều kiện mà marginal không nhìn thấy; chuỗi càng
  lệch marginal sẵn (skew_sticky) khoảng cách càng hẹp tương đối
  (B=20: 2,5280 so 2,8250).
- **Điểm cặp sai hướng tệ hơn không có điểm cặp**: scorer hoán vị hàng
  (tin chuỗi alt trong khi thật sticky, hoặc ngược lại) cho
  E=2,0491 < marginal 2,2933 ở B=20. Ngược lại điểm cặp pha loãng
  `s = α·P + (1-α)·q0` khôi phục phần lớn khoảng cách rất sớm:
  α=1/4 đã đạt 2,5600/2,6624, α=3/4 đạt 2,6560 — điểm cặp thô mà đúng
  hướng đã gần đủ; điểm cặp tự tin mà sai hướng thì hại.
- **Độ dài chấp nhận cao không phải tăng tốc** (đúng cảnh báo của
  abstract): verify 1/20/nút, draft cố định 1/5 — cây pairwise B=20 có
  E=2,6624 nhưng throughput 3,0520, thua chuỗi đơn E=0,7685 throughput
  3,9301. Ngân sách tối ưu sụp nhanh theo chi phí verify/nút: chi phí
  0,01 → B*=9, 0,02 → 6, 0,05 → 3, từ 0,10 → B*=1 (draft một token).
  Ở chi phí verify cao, marginal và pairwise cho throughput bằng nhau
  vì cả hai cùng co về cây một nút — lợi thế chấm điểm chỉ tồn tại khi
  verify đủ rẻ để cây đủ lớn.
- **Chi phí verify theo topology đổi bài toán ngân sách**: cùng ngân
  sách 30 đơn vị chi phí, chi phí phẳng/nút mua được E=3,0656 còn chi
  phí attention tổng-độ-sâu chỉ mua E=2,3600 (DP exact cả hai). Cây
  greedy pairwise B=20 có tổng độ sâu 52 — cây sâu đắt gấp 2,6 lần số
  nút của nó dưới chi phí attention, nên tối ưu hoá kernel theo topology
  (điều abstract nêu) tương đương nới ngân sách cây thật.
- **Hình dạng chi phí draft quyết định tính khả thi**: cùng cây B=20,
  draft block cố định 1/5 cho throughput 3,0520; draft tự hồi quy
  1/5/tầng còn 1,8312; 1/5/nút còn 0,7325 — dưới cả không suy đoán (1,0).
  Drafter song song rẻ là điều kiện tiên quyết, cây chỉ là phần sau.
- **Khoảng cách lớn dần theo vocab và độ sâu**: P(stay)=3/5, L=8, B=60:
  V=2 marginal 4,8920 so pairwise 5,0541; V=6: 2,1267 so 2,7056.
  Vocab lớn, marginal đều càng lãng phí nút vào nhánh không nhất quán
  có điều kiện.
- **Bão hoà ngân sách**: sticky L=5, E tăng 1,4000 (B=5) → 2,6624 (20)
  → 4,0299 (80) → 5,0000 (363, cây đầy); giá trị nút biên trung bình
  rơi 0,28 → 0,0138. Phần lớn độ dài chấp nhận mua được bằng vài chục
  nút đầu; đuôi cây đầy gần như chỉ tốn verify.

## Chạy

```bash
python3 -m unittest discover -s tests   # 17 test
python3 -m benchmarks.bench             # 10 bảng, ~7 giây
```

## English summary

Exact finite model (rational arithmetic, pure standard library) of
pairwise-scored tree speculative decoding, self-formalised from the
PASTree abstract (arXiv:2612.38485; abstract only — the SGLang system
and 1.17x/1.14x speedups are not reproduced). Target is a first-order
Markov chain; a draft tree's expected accepted length is the sum of
true path probabilities of its nodes. Findings: greedy expansion by
exact pairwise scores equals the DP-optimal tree in every family and
in a 300-chain census (300/300), while marginal-score greedy is
optimal in only 11/300 (mean gap 0.1826) and degenerates to
breadth-first under uniform marginals, never reaching depth 4 at
B=20/L=5. A context-confused pairwise scorer is worse than marginals
(2.0491 vs 2.2933); a quarter-strength correct pairwise blend already
recovers most of the gap. Acceptance length is not speedup: at verify
cost 1/20 per node the B=20 tree loses throughput to a plain chain,
the optimal budget collapses to 1 node at cost >= 0.10/node, and
attention-style sum-of-depths verify cost buys far less acceptance
than flat per-node cost at equal budget (2.3600 vs 3.0656 at budget 30).
