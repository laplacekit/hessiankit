-- Sets the names in prose in the wordmark face (assets/brand.scss), each like
-- its own wordmark: "hessian" or "laplace" plain, "kit" bold in the name's
-- colour (hessiankit's teal, laplacekit's own colour).
-- Code spans and plain text are left alone.

local NAMES = {
  hessiankit = { "hessian", "brand-hessiankit" },
  laplacekit = { "laplace", "brand-laplacekit" },
}

function Strong(el)
  if #el.content ~= 1 or el.content[1].t ~= "Str" then
    return nil
  end

  local name = NAMES[el.content[1].text]

  if name == nil then
    return nil
  end

  local content = { pandoc.Str(name[1]), pandoc.Strong({ pandoc.Str("kit") }) }

  return pandoc.Span(content, { class = "brand " .. name[2] })
end
