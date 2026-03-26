# Монгол дохионы хэлний 35 үсэг таних системийн dataset төлөвлөгөө

## 1. Төслийн зорилго
Энэ dataset-ийн зорилго нь Монгол кирилл цагаан толгойн бүх үсгийг гарын дохионоос таньж,
Python дээр realtime хөрвүүлэгч систем сургах сургалтын өгөгдөл бэлтгэхэд оршино.

Систем дараах ангиллуудыг танина:
- 35 үсэг
- NO_SIGN
- SPACE
- DELETE

Нийт анхны ангиллын тоо:
38 класс

---

## 2. Dataset-ийн бүтэц

Dataset нь 2 үндсэн хэсэгтэй байна:

### A. Static dataset
Хөдөлгөөнгүй эсвэл нэг позоор илэрхийлэгддэг үсгүүд
- зураг эсвэл frame sample
- landmark sample
- нэг агшны ангилал

### B. Dynamic dataset
Хөдөлгөөн ордог үсгүүд болон тусгай gesture-үүд
- video sequence
- landmark sequence
- дараалал дээр суурилсан ангилал

---

## 3. Анхны label list

### Үсгүүд
А, Б, В, Г, Д, Е, Ё, Ж, З, И, Й, К, Л, М, Н, О, Ө, П, Р, С, Т, У, Ү, Ф, Х, Ц, Ч, Ш, Щ, Ъ, Ы, Ь, Э, Ю, Я

### Тусгай класс
- NO_SIGN
- SPACE
- DELETE

---

## 4. Sample тооны зорилт

### 4.1 Static class бүрт
Анхны minimum зорилт:
- нэг класс бүрт 800 зураг/frame sample

Илүү сайн зорилт:
- нэг класс бүрт 1500 sample

### 4.2 Dynamic class бүрт
Анхны minimum зорилт:
- нэг класс бүрт 250 sequence

Илүү сайн зорилт:
- нэг класс бүрт 500 sequence

---

## 5. Data collection-ийн minimum зорилт

### Static классууд
Хэрэв 31 static үсэг + SPACE + NO_SIGN = 33 static класс гэж үзвэл:

33 × 800 = 26,400 static sample

### Dynamic классууд
Хэрэв Й, Щ, Ю, Я, DELETE = 5 dynamic класс гэж үзвэл:

5 × 250 = 1,250 dynamic sequence

### Нийт minimum зорилт
- static sample: 26,400
- dynamic sequence: 1,250

Энэ бол minimum prototype dataset.

---

## 6. Хүмүүсийн тоо

Dataset-ийг зөв болгохын тулд олон хүнээс авах ёстой.

### Minimum
- 10 хүн

### Илүү сайн
- 20–30 хүн

### Яагаад?
Учир нь гарын:
- хэмжээ
- хурууны урт
- хөдөлгөөний хэв маяг
- камер барих өнцөг
- хурд

ялгаатай байдаг.

---

## 7. Хүн бүрээс цуглуулах нөхцөл

Нэг хүнээс data авахдаа:
- 2 өөр гэрэл
- 2 өөр background
- 2 өөр камерын зай
- 2 өөр өнцөг

жишээ нь:
1. дотор өрөөний хэвийн гэрэл
2. илүү сул гэрэл
3. цайвар background
4. бараан background
5. камер ойр
6. камер дунд зайтай

---

## 8. Sample цуглуулах дүрэм

### Static sign-д
- нэг үсгийг 2–3 секунд барина
- олон frame авна
- frame бүрийг ашиглахгүй, интервалтай хадгална
- тухайн үсгийг бага зэрэг өөр өнцгөөр давтана

### Dynamic sign-д
- sequence урт: 20–40 frame
- эхлэл, хөдөлгөөн, төгсгөл бүгд орсон байх
- хөдөлгөөнийг хэт хурдан, хэт удаан, дундаж хурдаар тус тус авна

---

## 9. Metadata заавал хадгалах

Dataset-ийн sample бүрт дараах metadata байна:

- label
- class_id
- user_id
- session_id
- file_path
- type (static/dynamic)
- hand_count
- lighting
- background
- camera_distance
- timestamp

---

## 10. Train / Validation / Test хуваалт

### Санал болгох хуваалт
- Train: 70%
- Validation: 15%
- Test: 15%

### Чухал дүрэм
Нэг хүний бүх өгөгдлийг random хольж болохгүй.

Илүү зөв нь:
- user-independent split хийх

Жишээ:
- train дээр 7 хүн
- validation дээр 1–2 хүн
- test дээр 2 хүн

Ингэснээр model шинэ хүн дээр хэр ажиллаж байгааг бодитоор хэмжинэ.

---

## 11. Өгөгдөл цэвэрлэх дүрэм

Дараах sample-уудыг dataset-ээс хасна:
- гар бүрэн харагдахгүй
- motion blur хэт их
- label буруу
- landmark огт баригдаагүй
- нэг зураг дээр өөр дохио орсон
- хэт давхардсан ижил sample

---

## 12. Feature extraction төлөвлөгөө

### Эхний шат
MediaPipe Hands ашиглана.

Нэг гарын хувьд:
- 21 landmark
- x, y, z координат

Хоёр гарын боломжтой өргөтгөл:
- 42 landmark

### Ашиглах feature
- raw normalized landmarks
- landmark хоорондын distance
- өнцөг
- хөдөлгөөний delta (dynamic дээр)

---

## 13. Augmentation төлөвлөгөө

### Image-based augmentation
- slight rotation
- brightness change
- zoom in/out
- horizontal shift

### Landmark-based augmentation
- жижиг random noise
- scale variation
- translation normalization

Анхаарах зүйл:
Хэт их augmentation хийж дохионы утгыг эвдэж болохгүй.

---

## 14. Evaluation хэмжүүрүүд

Dataset бэлэн болсны дараа дараах хэмжүүрүүдээр үнэлнэ:
- overall accuracy
- per-class accuracy
- precision
- recall
- F1-score
- confusion matrix

Ялангуяа дараахийг тусад нь шалгана:
- хамгийн их андуурагдаж буй үсгүүд
- static vs dynamic performance
- user-independent test performance

---

## 15. Эрсдэл ба шийдэл

### Эрсдэл 1
Зарим үсэг хоорондоо төстэй

#### Шийдэл
- landmark feature сайжруулах
- илүү олон өнцөгтэй sample авах
- confusion pair analysis хийх

### Эрсдэл 2
Dynamic үсэгт data багадах

#### Шийдэл
- sequence collector тусад нь хийх
- dynamic классуудыг илүү олон давталтаар авах

### Эрсдэл 3
System байнга ямар нэг үсэг таах

#### Шийдэл
- NO_SIGN класс нэмэх
- confidence threshold ашиглах

---

## 16. Dataset цуглуулах ажлын дараалал

### 1-р алхам
Label map батлах

### 2-р алхам
Үсэг бүрийн reference guide бэлдэх

### 3-р алхам
Collector tool хийх

### 4-р алхам
Pilot collection хийх (2–3 хүн)

### 5-р алхам
Алдаагаа засах

### 6-р алхам
Full collection хийх

### 7-р алхам
Data cleaning хийх

### 8-р алхам
Processed dataset үүсгэх

---

## 17. Анхны амжилтын шалгуур

Dataset сайн цугларсан гэж үзэх minimum нөхцөл:
- бүх 35 үсэг бүгд data-тай болсон
- NO_SIGN, SPACE, DELETE data-тай болсон
- дор хаяж 10 хүн оролцсон
- static class бүр 800+ sample болсон
- dynamic class бүр 250+ sequence болсон
- metadata бүрэн хадгалагдсан

---

## 18. Дараагийн шат

Dataset бэлэн болсны дараа:
1. static classifier сургана
2. dynamic classifier сургана
3. realtime pipeline хийнэ
4. text builder хийнэ
5. confusion analysis тайлан гаргана