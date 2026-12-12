#include "wavio.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace andean {
namespace wavio {

namespace {

void put32 (std::vector<uint8_t>& b, uint32_t v)
{
	b.push_back (uint8_t (v & 0xff));
	b.push_back (uint8_t ((v >> 8) & 0xff));
	b.push_back (uint8_t ((v >> 16) & 0xff));
	b.push_back (uint8_t ((v >> 24) & 0xff));
}

void put16 (std::vector<uint8_t>& b, uint16_t v)
{
	b.push_back (uint8_t (v & 0xff));
	b.push_back (uint8_t ((v >> 8) & 0xff));
}

uint32_t get32 (const uint8_t* p)
{
	return uint32_t (p[0]) | (uint32_t (p[1]) << 8) | (uint32_t (p[2]) << 16) |
	       (uint32_t (p[3]) << 24);
}

uint16_t get16 (const uint8_t* p)
{
	return uint16_t (uint16_t (p[0]) | (uint16_t (p[1]) << 8));
}

} // namespace

bool writeStereoFloat32 (const std::string& path, const float* left, const float* right,
                         size_t frames, uint32_t sampleRate)
{
	if (! left || ! right)
		return false;
	FILE* f = fopen (path.c_str (), "wb");
	if (! f)
		return false;

	const uint32_t dataBytes = uint32_t (frames * 2 * 4);
	std::vector<uint8_t> header;
	header.reserve (44);

	header.insert (header.end (), {'R', 'I', 'F', 'F'});
	put32 (header, 36 + dataBytes);
	header.insert (header.end (), {'W', 'A', 'V', 'E'});
	header.insert (header.end (), {'f', 'm', 't', ' '});
	put32 (header, 16);
	put16 (header, 3); // WAVE_FORMAT_IEEE_FLOAT
	put16 (header, 2); // channels
	put32 (header, sampleRate);
	put32 (header, sampleRate * 2 * 4);
	put16 (header, 8);
	put16 (header, 32);
	header.insert (header.end (), {'d', 'a', 't', 'a'});
	put32 (header, dataBytes);

	bool ok = fwrite (header.data (), 1, header.size (), f) == header.size ();

	const size_t chunk = 8192;
	std::vector<float> interleaved (chunk * 2);
	size_t written = 0;
	while (ok && written < frames)
	{
		const size_t n = (frames - written) < chunk ? (frames - written) : chunk;
		for (size_t i = 0; i < n; ++i)
		{
			interleaved[i * 2] = left[written + i];
			interleaved[i * 2 + 1] = right[written + i];
		}
		ok = fwrite (interleaved.data (), sizeof (float), n * 2, f) == n * 2;
		written += n;
	}

	fclose (f);
	return ok;
}

bool read (const std::string& path, Audio& out)
{
	FILE* f = fopen (path.c_str (), "rb");
	if (! f)
		return false;
	fseek (f, 0, SEEK_END);
	const long fileSize = ftell (f);
	fseek (f, 0, SEEK_SET);
	if (fileSize < 44)
	{
		fclose (f);
		return false;
	}
	std::vector<uint8_t> buf (static_cast<size_t> (fileSize));
	const bool readOk = fread (buf.data (), 1, buf.size (), f) == buf.size ();
	fclose (f);
	if (! readOk)
		return false;

	if (memcmp (buf.data (), "RIFF", 4) != 0 || memcmp (buf.data () + 8, "WAVE", 4) != 0)
		return false;

	uint16_t format = 0, channels = 0, bits = 0;
	uint32_t rate = 0;
	const uint8_t* data = nullptr;
	uint32_t dataBytes = 0;

	size_t pos = 12;
	while (pos + 8 <= buf.size ())
	{
		const uint8_t* id = buf.data () + pos;
		const uint32_t len = get32 (buf.data () + pos + 4);
		const size_t body = pos + 8;
		if (memcmp (id, "fmt ", 4) == 0 && body + 16 <= buf.size ())
		{
			format = get16 (buf.data () + body);
			channels = get16 (buf.data () + body + 2);
			rate = get32 (buf.data () + body + 4);
			bits = get16 (buf.data () + body + 14);
			if (format == 0xFFFE && body + 26 <= buf.size ())
				format = get16 (buf.data () + body + 24); // WAVE_FORMAT_EXTENSIBLE
		}
		else if (memcmp (id, "data", 4) == 0)
		{
			data = buf.data () + body;
			dataBytes = uint32_t (body + len <= buf.size () ? len : buf.size () - body);
		}
		pos = body + len + (len & 1);
	}

	if (! data || channels == 0 || rate == 0)
		return false;

	const uint32_t bytesPerSample = bits / 8;
	if (bytesPerSample == 0)
		return false;
	const size_t frames = dataBytes / (bytesPerSample * channels);
	out.sampleRate = rate;
	out.left.assign (frames, 0.0f);
	out.right.assign (frames, 0.0f);

	for (size_t i = 0; i < frames; ++i)
	{
		float v[2] = {0.0f, 0.0f};
		for (uint16_t c = 0; c < 2; ++c)
		{
			const uint16_t srcCh = c < channels ? c : 0;
			const uint8_t* p = data + (i * channels + srcCh) * bytesPerSample;
			float s = 0.0f;
			if (format == 3)
			{
				if (bits == 32)
				{
					float tmp = 0.0f;
					memcpy (&tmp, p, 4);
					s = tmp;
				}
				else if (bits == 64)
				{
					double tmp = 0.0;
					memcpy (&tmp, p, 8);
					s = float (tmp);
				}
			}
			else
			{
				if (bits == 16)
					s = float (int16_t (get16 (p))) / 32768.0f;
				else if (bits == 32)
					s = float (int32_t (get32 (p))) / 2147483648.0f;
				else if (bits == 24)
				{
					int32_t v24 = int32_t (p[0]) | (int32_t (p[1]) << 8) | (int32_t (p[2]) << 16);
					if (v24 & 0x800000)
						v24 |= ~0xFFFFFF;
					s = float (v24) / 8388608.0f;
				}
				else if (bits == 8)
					s = (float (p[0]) - 128.0f) / 128.0f;
			}
			v[c] = s;
		}
		out.left[i] = v[0];
		out.right[i] = v[1];
	}
	return true;
}

std::string baseName (const std::string& path)
{
	size_t slash = path.find_last_of ("\\/");
	std::string name = slash == std::string::npos ? path : path.substr (slash + 1);
	size_t dot = name.find_last_of ('.');
	return dot == std::string::npos ? name : name.substr (0, dot);
}

} // namespace wavio
} // namespace andean
