# Szablon sprawozdania laboratoryjnego

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 8 / Projekt generacyjny cz. 3 – generowanie i ocena tekstu
**Autor / grupa:** Mateusz Pluta / GL 5.03
**Data:** 03.12.2026r.

## 1. Cel ćwiczenia

Wczytanie modelu Char-RNN z lab. 7 i sprawdzenie, jak długość tekstu startowego, temperatura oraz filtry top-k i top-p wpływają na wygenerowaną kontynuację. Porównanie próbek własnego modelu z polskim modelem papuGaPT2.

## 2. Metoda i implementacja

- **Narzędzia:** Python, PyTorch, Hugging Face Transformers (papuGaPT2).
- **Notatnik:** https://github.com/mattty1/Speech-Recognition.git
- **Model:** checkpoint best z lab. 7 (char_rnn_best.pt, krok 3900, val PPL = 5.095): GRU, 1 warstwa, emb = 32, hidden = 128, V = 101. Architekturę odtworzono z zapisanej konfiguracji, wagi wczytano przez torch.load i load_state_dict, a słownik (stoi, itos) pochodzi z checkpointu. SEKW = 40 (wartość ze sprawozdania z lab. 7).
- **Teksty startowe:** wszystkie znaki występują w słowniku, a modelowi podawano cały tekst startowy.

| Początek | Tekst | Długość |
|---|---|---|
| krótki, z korpusu | Pan Wokulski wszedł do sklepu | 29 |
| krótki, inny temat | Astronauta uruchomił komputer | 29 |
| długi, z korpusu | Było rano. Pan Wokulski wszedł do sklepu | 40 (= SEKW) |

- **Dekodowanie:** po 150 nowych znaków dla każdego początku. Greedy (raz), próbkowanie bez filtra dla T = 0.3, 0.8, 1.0, 1.5 i 2.0 (własna wysoka wartość), top-k = 5 oraz top-p = 0.9 (oba przy T = 1.0). W próbach z losowaniem użyto ziaren 0, 1, 2. Urządzenie: CPU.

## 3. Wyniki

W fragmentach znak ↵ oznacza koniec linii. Wszystkie 66 próbek jest w notatniku.

**Wpływ dekodowania.** Kontynuacje początku krótki, z korpusu (ziarno 0):

```
Greedy      :  podobne do sklepu podobne do sklepu podobne do sklepu podobne do sklepu podobne do sklepu podobne do sklepu podobne do sklepu podobne do sklepu podob
T = 0.3     :  pan Tomasz spotkach i powiedzieć się i pan Tomasz przed szary i za szereg w stronie stary i za którą sposób podobnym szeptał Wokulskiego pod sztakowe
T = 0.8     : ję po drzewać? — spytał Angegdzie zaszedł stary po tej chwili nie za siebie zresztą ludzia — zakończono ku się był baron, że jest ojcem dobra i tylko 
T = 1.0     : ję, że tak przemysławie, wdedł 46 z sumy ksi zapewne są wy tego postanie słuszcza, więc tam przykruczyń!… W których, że Liżone zego germanie; i tylko 
T = 1.5     : ję, że fażrażając Wokulski ekujek zasumiał t zapeęła…↵↵Odrzucie panowem i łaska (I — sakta — Wokulu wyoble ci bać — zesz, że jej! Ligajmniej Wiet rmus
T = 2.0     : ję. Jaźflę?… putenW!↵↵Ze IdeB, 46Msię!…) kst zapeęła…↵↵O3y przedpokojeli — czecu…↵*—…,… tam mój…↵Xu…↵↵—! N ci bać —; nic, że jej! Lig jad…↵↵ZDejtyku z
top-k = 5   : . Wyszerdziesz między po wszystko za siebie, co po chwili za podobno z kilku stosunki, który za którą spad od pannę; nie pacha ze szale dobra do nas n
top-p = 0.9 : . Wychodzą przemysławicza do dozkuznąć drzwi zapewne szafy przed sklepu i zaszcząć więcej myślę, że w ostatni barona nie pachowie o germiesz miesikane
```

Liczba cyfr i znaków * ; ( ) w 9 próbkach na ustawienie (3 początki × 3 ziarna, razem 1350 znaków):

| Ustawienie | T = 0.3 | T = 0.8 | T = 1.0 | T = 1.5 | T = 2.0 | top-k = 5 | top-p = 0.9 |
|---|---|---|---|---|---|---|---|
| Cyfry i znaki specjalne | 0 | 0 | 7 | 9 | 32 | 1 | 0 |

**Efekty widoczne w kilku ziarnach.** Przy T = 0.3 różne ziarna kończą w tych samych frazach (pan Tomasz, powiedzieć się). To samo ziarno przy różnych ustawieniach daje podobny początek:

```
T = 0.3, ziarno 0 :  pan Tomasz spotkach i powiedzieć się i pan Tomasz przed szary i za szereg w stronie stary i za którą sposób podobnym szeptał Wokulskiego pod sztakowe
T = 0.3, ziarno 1 :  pan Tomasz szaleje, że pan Tomasz pan Tomasz się do sklepu i pan Tomasz za powiedzieć się w stanali się w końcu wielkiego odpowiedział się z kazał si
T = 0.3, ziarno 2 :  panna Izabela powiesz, że pan Tomasz mieszkanie podobne spostrzegł na rodziny i korzeć za powiedzieć się pan Tomasz po chwili powiedzieć w tym co pod
```

```
T = 1.0, ziarno 2     :  państwo.↵↵Tymczawem, że wzginał klaczy, a że nas deszte spatrzywanie graniony. Bardzo umacze, potem wyglądany jaka wybrzy drugi naresztą. Tek wyono w
T = 1.5, ziarno 2     :  państwo.↵↵Tymczawem, Bierze, będzie czuda, którzę syjnel.↵↵Mizyty! nagrażmożonie.↵↵— Huzjo,, krzykki z sprawduję akweb stop, kilkareszol. Żybywcono l
top-k = 5, ziarno 2   :  państwo.↵↵Tymczasem, że w pierwszą duszy dobrze, który na pierwszemu i powożeniem pana Izabeli z nim z sprawdę i wygodnie przypomniewać siedziałem na
top-p = 0.9, ziarno 2 :  państwo.↵↵Tymczasem bywał piękne na czując dyrek dostając pięć…↵↵— Więc dobro, tak może jest, potem wyglądają jakiegoś stopnych naresztą. Tek wysto n
```

**Wpływ początku.** Kontynuacje początku spoza korpusu (T = 0.8, ziarno 0) kończą się tym samym fragmentem co początku z korpusu:

```
krótki-inny, T = 0.8, ziarno 0   : zając drzwiać przyjąć ciągnem, za którym ksi chodził się rzekł się o siebie zresztą ludzia z Wokulskiego i ci barona nie, że jest ojcem dobra i tylko 
krótki-korpus, T = 0.8, ziarno 0 : ję po drzewać? — spytał Angegdzie zaszedł stary po tej chwili nie za siebie zresztą ludzia — zakończono ku się był baron, że jest ojcem dobra i tylko 
```

**Krótki i długi początek** (ta sama tematyka). W 9 z 21 par próbek (oraz w greedy) kontynuacje są identyczne, np.:

```
krótki : ję po drzewać? — spytał Angegdzie zaszedł stary po tej chwili nie za siebie zresztą ludzia — zakończono ku się był baron, że jest ojcem dobra i tylko 
długi  : ję po drzewać? — spytał Angegdzie zaszedł stary po tej chwili nie za siebie zresztą ludzia — zakończono ku się był baron, że jest ojcem dobra i tylko 
```

W pozostałych parach różnią się, zwykle już w pierwszych znakach, ale jakość jest podobna (T = 1.0, ziarno 1):

```
krótki :  tu dodać… Majał mego — odpowiedział panna Izabela. — Czyważ spółkach.↵↵— Nie Wokulski — mówił zdejwyża zaleciał ma kończka potojąc głową razu na ra p
długi  :  tudobumu… Majał mego rozmaliłem wsiad spółki, w naszych wykiedy w cińkanną, wielki i oczytło.↵↵— Więc prólność i piorę cię poto?… To i ibla w nasze p
```

**Porównanie z papuGaPT2.** Model: flax-community/papuGaPT2. Ustawienia: T = 1.0, top-p = 0.9 (top_k = 0, żeby wyłączyć domyślny filtr), ziarna 0, 1, 2, kontynuacja obcięta do 150 znaków, tak jak w Char-RNN.

Początek: Pan Wokulski wszedł do sklepu (ziarno 1 i 2)

```
Char-RNN  :  tu dodać… Majał masz — odparł Wokulski pierwszą na którą okazą do czuł mnie teraz się i panna Izabela pierwszy i piek i warunkowi się cię na kazuje p
papuGaPT2 :  przed nadchodzącym dniem świątecznym, kiedy Kaczka został rzucona, a wokół niego stała owad. Stanął pod oknem i zamknął drzwi. Rozglądając się, dosze
```

```
Char-RNN  :  państwo.↵↵Tymczasem bywał piękne na czując dyrek dostając pięć…↵↵— Więc dobro, tak może jest, potem wyglądają jakiegoś stopnych naresztą. Tek wysto n
papuGaPT2 :  i udał się do lady... - Dzień dobry! Mam na imię Mikołaj. Nie chowam go w szafie, a jeśli chcesz, to czemu nie - odpowiedział nieśmiało." - Wszystko 
```

Początek: Astronauta uruchomił komputer (ziarno 1 i 2)

```
Char-RNN  : owanie, a mówiono był rozmaliłem wszystko — miał na którą okazą. W ciekając z Wokulskiego twoją pan Ignacy.↵↵— Miał kończywnymi, pani Mraczewski nie p
papuGaPT2 :  pokładowy Sonda 2550 Kauczuka, którego szczątki zostały odnalezione na pustyni w Stanie Kolorado. – Zbiornik zodiakalny to malutki homar, ale jego ek
```

```
Char-RNN  :  marszawka, jak przestrzenie, będzie stawał się w kilka lubiega.↵↵— Więc dobro, tak może jest, potem wyglądają jakiegoś stopnych naresztą. Tek wysto n
papuGaPT2 :  pokładowy kursujący na Ziemi. Zdjęcia z tego wydarzenia umieścił w sieci. Nie wiadomo, kim był astronauta.↵Astronauta zamiast udać się na Marsa, uczy
```

## 4. Analiza i interpretacja

- **Temperatura:** greedy zapętla się już po kilku słowach (podobne do sklepu powtarzane przez 150 znaków, dla drugiego początku powiedzieć się z). Przy T = 0.3 słowa są w większości poprawne, ale powtarzają się (pan Tomasz pan Tomasz, powiedzieć się), a gramatyka i sens się sypią. Przy T = 0.8 pojawiają się myślniki dialogowe i akapity, ale też zniekształcone słowa (Angegdzie, spatrzywanie). Przy T = 1.0 jest więcej nieistniejących słów i pojawiają się cyfry (46), a przy T = 1.5 większość słów jest zniekształcona.
- **T = 2.0 względem T = 1.5:** dodatkowa temperatura prawie całkowicie rozbiła tekst. Cyfr i znaków specjalnych jest 32 zamiast 9, pojawiają się ciągi znaków interpunkcyjnych i wielkie litery w środku słów (putenW, IdeB), a przy T = 1.5 widać jeszcze dialogi i imiona (Wokulski). Przy tym samym ziarnie oba ustawienia zawierają te same fragmenty (zapeęła, ci bać), więc wyższa temperatura deformuje ten sam przebieg losowań.
- **Top-k i top-p:** względem T = 1.0 bez filtra niemal znikają cyfry i znaki specjalne (1 i 0 zamiast 7), a zdania mają interpunkcję i dialogi. Nieistniejące słowa jednak zostają (przemysławicza, krochuszcie, przypomniewać). Na tych próbkach top-k = 5 daje nieco mniej zniekształceń niż top-p = 0.9, ale to ocena subiektywna.
- **Ziarna:** różne ziarna dają inne teksty, ale to samo ziarno daje podobny początek przy różnych ustawieniach (ziarno 2: państwo.↵↵Tymczas… przy T = 1.0, 1.5, top-k i top-p). Przy niskiej temperaturze wszystkie ziarna zbiegają do tych samych fraz, więc niska temperatura zmniejsza zróżnicowanie.
- **Związek z początkiem i spójność:** model uwzględnia początek tylko lokalnie (np. dokańcza słowo komputer → owanie), a potem dryfuje do słownictwa Lalki (pan Tomasz, panna Izabela, Mraczewski, baron). Dla początku spoza korpusu w żadnej z przejrzanych próbek nie utrzymał tematu kosmosu ani komputerów. Zdania nie mają sensu ani wątku, ale zachowują format książki (dialogi, wielokropki, akapity).
- **Powtórzenia:** występują przy greedy i T = 0.3. Wyższa temperatura je usuwa, ale kosztem pisowni. Ograniczyć je można filtrami i średnią temperaturą (przetestowano top-k i top-p przy T = 1.0), a dodatkowo blokadą powtórzeń lub karą za powtórzenia (niesprawdzone).
- **Dodatkowy kontekst:** długi początek (40 znaków) nie pomógł. W 9 z 21 par próbek kontynuacje są identyczne, w greedy również, a w pozostałych 12 różnice pojawiają się zwykle od razu (w 10 z nich w ciągu pierwszych 17 znaków) i nie zmieniają jakości ani tematu. Dodany fragment (Było rano.) niesie mało informacji, więc bardziej treściwy kontekst mógłby dać inny efekt.
- **Char-RNN a papuGaPT2:** papuGaPT2 pisze poprawne słowa i zdania, a Char-RNN tworzy nieistniejące słowa. papuGaPT2 utrzymał temat kosmosu we wszystkich trzech ziarnach (astronauta, sonda, Ziemia, Mars), a Char-RNN w żadnym. Dla początku z korpusu papuGaPT2 rozwinął scenę sklepu tylko raz (udał się do lady), a pozostałe próbki odeszły od tematu. Ma też błędy (Kaczka został rzucona, stała owad) i zmyśla fakty (Sonda 2550 Kauczuka, Stan Kolorado). Char-RNN za to naśladuje styl i postacie Lalki (myślniki dialogowe, pan Ignacy, Mraczewski), czego papuGaPT2 nie robi. Różnice wynikają z tokenizacji (znaki vs podsłowa BPE, więc Char-RNN składa każde słowo od zera), skali (ok. 78 tys. parametrów vs ponad 100 mln) i danych (jedna książka, ok. 0.6 mln znaków, vs duży korpus polskich tekstów z internetu).
- **Ograniczenia:** tylko 3 ziarna, ocena jakościowa i częściowo subiektywna, jeden model Char-RNN (checkpoint po 3900 krokach), papuGaPT2 nie był dostrojony do Lalki.

## 5. Wnioski

- Najbardziej na jakość tekstu wpływa temperatura: greedy i T = 0.3 zapętlają się, a T ≥ 1.5 niszczy pisownię. Filtry top-k i top-p przy T = 1.0 usuwają cyfry i znaki specjalne, ale nie naprawiają zniekształconych słów.
- Do generowania własnym modelem wybrano T = 1.0 z top-k = 5, bo w próbkach nie zapętla się jak greedy i T = 0.3, nie sypie cyframi i znakami jak T ≥ 1.0 bez filtra i daje najmniej zniekształconych słów przy zachowanej różnorodności między ziarnami. Mieszanych ustawień (np. T = 0.8 z filtrem) nie testowano.
- Char-RNN jest wyraźnie słabszy od papuGaPT2 pod względem poprawności, spójności i utrzymania tematu, ale jest bardzo mały, uczy się na jednej książce i naśladuje jej styl. Poprawę mogłyby dać większy korpus, większy model i dłuższy trening.

---

## Kryteria oceny (rubryka)

| Element | Waga |
|---|---|
| Poprawność implementacji | 40% |
| Wyniki i ich interpretacja | 30% |
| Czytelność kodu (PEP8, komentarze) | 20% |
| Wnioski | 10% |

Próg zaliczenia sprawozdań (O1): 90%. Oddanie: do tygodnia po zajęciach.

---

Prowadzący: dr Tomasz Cieplak / mgr inż. Patryk Marek, Rok akademicki: 2026/27
